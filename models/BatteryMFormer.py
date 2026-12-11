import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Embed import PositionalEmbedding
from layers.SelfAttention_Family import ACAttentionLayer, ACFullAttention
from layers.Transformer_EncDec import BattMDecoder, BattMDecoderLayer


class SOCPatchEncoder(nn.Module):
    def __init__(self, d_model, d_ff, fixed_len, cycle_count, dropout, kernel_size, stride):
        super().__init__()
        self.d_model = d_model
        self.num_patches = math.floor((fixed_len - kernel_size) / stride) + 1
        self.patch_embedding = nn.Conv1d(4, d_model, kernel_size, stride=stride, bias=False)
        self.patch_norm = nn.LayerNorm(d_model)
        self.temporal_encoder = nn.Sequential(
            nn.Linear(cycle_count, d_ff, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, 1),
        )

    def forward(self, x, mask):
        b, cycles, channels, length = x.shape
        patches = self.patch_embedding(x.reshape(b * cycles, channels, length))
        patches = patches.view(b, cycles, self.d_model, self.num_patches)
        patches = patches.permute(0, 3, 1, 2).reshape(b * self.num_patches, cycles, self.d_model)
        patches = self.patch_norm(patches)
        patch_mask = mask[:, None, :].expand(-1, self.num_patches, -1).reshape(
            b * self.num_patches, cycles, 1
        )
        patches = patches * patch_mask.to(patches.dtype)
        patches = self.temporal_encoder(patches.transpose(1, 2))
        return patches.reshape(b, self.num_patches, self.d_model)


class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout):
        super().__init__()
        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out_linear = nn.Linear(hidden_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        out = self.out_linear(self.dropout(F.relu(self.in_linear(x))))
        return self.norm(self.dropout(out) + x if x.shape[-1] == out.shape[-1] else out)


class Model(nn.Module):
    def __init__(self, configs, init_value_memory=None):
        super().__init__()
        self.feature_type = getattr(configs, "feature_type", "curve")
        self.input_dim = int(configs.enc_in)
        self.early_cycle_threshold = int(configs.early_cycle_threshold)
        self.fixed_len = int(configs.charge_discharge_length)
        self.d_model = int(configs.d_model)
        self.d_ff = int(configs.d_ff)
        self.d_ffs = int(configs.d_ffs)
        self.d_llm = int(configs.d_llm)
        self.k_dim = int(configs.k_dim)
        self.num_query = int(configs.num_query)
        self.num_slots = int(configs.num_slots)
        self.top_k = int(configs.top_k) if int(configs.top_k) > 0 else None
        self.temperature = float(configs.temperature)
        self.num_segments = int(configs.num_segments)
        self.norm_eps = 1e-6

        kernel_size = min(int(configs.kernel_size), self.fixed_len)
        stride = int(configs.stride)
        self.soc_patch_encoder = SOCPatchEncoder(
            self.d_model,
            self.d_ffs,
            self.fixed_len,
            self.early_cycle_threshold,
            configs.dropout,
            kernel_size,
            stride,
        )
        self.intra_embed = nn.Linear(self.fixed_len * 4, self.d_model)
        self.feature_embed = nn.Linear(self.input_dim, self.d_model)
        self.intra_MLP = nn.ModuleList(
            [MLPBlock(self.d_model, self.d_ff, self.d_model, configs.dropout) for _ in range(configs.e_layers)]
        )
        self.manual_feature_embed = nn.Linear(self.input_dim, self.d_model)
        self.pe = PositionalEmbedding(self.d_model)
        self.source_norm = nn.LayerNorm(self.d_model)

        self.aging_condition_embed = nn.Linear(self.d_llm, self.d_model)
        self.learnable_queries = nn.Parameter(torch.rand(self.num_query, self.d_model))
        self.aging_condition_query_linear = nn.Linear(self.d_model, self.d_model)
        self.decoder = BattMDecoder(
            [
                BattMDecoderLayer(
                    ACAttentionLayer(
                        ACFullAttention(False, configs.factor, attention_dropout=configs.dropout),
                        self.d_model,
                        configs.n_heads,
                    ),
                    ACAttentionLayer(
                        ACFullAttention(True, configs.factor, attention_dropout=configs.dropout),
                        self.d_model,
                        configs.n_heads,
                    ),
                    self.d_model,
                    self.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.d_layers)
            ]
        )

        if init_value_memory is None:
            self.M_val = nn.Parameter(torch.rand(self.num_slots, self.k_dim))
        else:
            self.M_val = nn.Parameter(torch.from_numpy(init_value_memory).float())
        self.query_generator = nn.Sequential(
            nn.Linear(self.d_model, self.d_ff),
            nn.Flatten(start_dim=-2),
            nn.Linear(self.d_ff * self.num_query, self.k_dim),
        )
        self.output_projection = nn.Linear(self.d_model * self.num_query, self.k_dim)
        self.gating_network = nn.Sequential(
            nn.Linear(self.k_dim * 2, self.d_model * 2),
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            nn.Linear(self.d_model * 2, self.k_dim),
            nn.Sigmoid(),
        )
        self.gating_network[0].bias.data.zero_()
        self.gating_network[-2].bias.data.zero_()
        self.life_predictor = nn.Linear(self.k_dim, 1)

    def _resize_cycles(self, x, mask):
        x = x[:, : self.early_cycle_threshold]
        mask = mask[:, : self.early_cycle_threshold]
        if x.size(1) < self.early_cycle_threshold:
            pad = self.early_cycle_threshold - x.size(1)
            x = F.pad(x, (0, 0) * (x.dim() - 2) + (0, pad))
            mask = F.pad(mask, (0, pad))
        return x, mask

    def _curve_source(self, x, mask):
        b, cycles, channels, length = x.shape
        if channels < 3:
            x = torch.cat([x, x.new_zeros(b, cycles, 3 - channels, length)], dim=2)
        x = x[:, :, :3]
        if length != self.fixed_len:
            x = F.interpolate(
                x.reshape(b * cycles, 3, length),
                size=self.fixed_len,
                mode="linear",
                align_corners=False,
            ).reshape(b, cycles, 3, self.fixed_len)
        half = self.fixed_len // 2
        capacity = x[:, :, 2:3]
        charge_capacity, discharge_capacity = capacity[..., :half], capacity[..., half:]

        def relative_soc(values, descending=False):
            minimum = values.amin(dim=-1, keepdim=True)
            span = (values.amax(dim=-1, keepdim=True) - minimum).clamp_min(self.norm_eps)
            normalized = (values - minimum) / span
            return 1 - normalized if descending else normalized

        # BatteryLife lacks an explicit SOC channel; normalized capacity preserves
        # the original model's rising charge and falling discharge SOC direction.
        soc = torch.cat(
            [relative_soc(charge_capacity), relative_soc(discharge_capacity, descending=True)],
            dim=-1,
        )
        curves = torch.cat([x, soc], dim=2)
        patch_tokens = self.soc_patch_encoder(curves, mask)
        cycle_tokens = self.intra_embed(curves.flatten(2))
        zeros = x.new_zeros(b, cycles, self.input_dim)
        return cycle_tokens + self.manual_feature_embed(zeros), patch_tokens

    def _feature_source(self, x):
        if x.size(-1) != self.input_dim:
            x = x[..., : self.input_dim]
            if x.size(-1) < self.input_dim:
                x = F.pad(x, (0, self.input_dim - x.size(-1)))
        return self.feature_embed(x), None

    def _unit_norm_keep_dir(self, x):
        x_float = x.float()
        return (x_float / x_float.norm(dim=-1, keepdim=True).clamp_min(self.norm_eps)).to(x.dtype)

    def compute_sparse_attention(self, query, memory):
        similarity = self._unit_norm_keep_dir(query).float() @ self._unit_norm_keep_dir(memory).float().t()
        k = memory.size(0) if self.top_k is None else min(self.top_k, memory.size(0))
        values, indices = torch.topk(similarity, k, dim=-1)
        attention = torch.softmax(values / max(self.temperature, 1e-4), dim=-1)
        weights = torch.zeros_like(similarity)
        weights.scatter_(-1, indices, attention)
        return weights.to(query.dtype)

    def forward(self, cycle_curve_data, curve_attn_mask, return_embedding=False):
        x, mask = self._resize_cycles(cycle_curve_data, curve_attn_mask)
        mask = mask.to(x.device)
        if x.dim() == 4:
            cycle_tokens, patch_tokens = self._curve_source(x, mask)
        elif x.dim() == 3:
            cycle_tokens, patch_tokens = self._feature_source(x)
        else:
            raise ValueError(f"Unsupported input shape: {tuple(x.shape)}")

        cycle_tokens = cycle_tokens * mask.to(cycle_tokens.dtype).unsqueeze(-1)
        for mlp in self.intra_MLP:
            cycle_tokens = mlp(cycle_tokens)
        source = cycle_tokens if patch_tokens is None else torch.cat([cycle_tokens, patch_tokens], dim=1)
        source = self.source_norm(source + self.pe(source))

        if patch_tokens is None:
            source_mask = mask
        else:
            source_mask = torch.cat([mask, torch.ones_like(patch_tokens[:, :, 0])], dim=1)
        cross_mask = (source_mask[:, None, None, :] <= 0).expand(-1, 1, self.num_query, -1)

        b = source.size(0)
        condition = self.aging_condition_embed(source.new_zeros(b, 1, self.d_llm))
        decoder_input = self.learnable_queries.unsqueeze(0).expand(b, -1, -1)
        decoder_input = decoder_input + self.aging_condition_query_linear(condition)
        decoder_output = self.decoder(
            decoder_input, source, condition_embed=condition, cross_mask=cross_mask
        )

        query = self._unit_norm_keep_dir(self.query_generator(decoder_output))
        memory = self._unit_norm_keep_dir(self.M_val)
        memory_value = self.compute_sparse_attention(query, memory) @ memory
        output = self.output_projection(decoder_output.reshape(b, -1))
        gate = self.gating_network(torch.cat([output, memory_value], dim=-1))
        embedding = output + gate * memory_value
        prediction = self.life_predictor(embedding)
        if return_embedding:
            return prediction, embedding
        return prediction
