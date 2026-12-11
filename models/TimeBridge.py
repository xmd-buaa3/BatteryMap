import copy
import math
from math import sqrt
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    def __init__(self, args, num_p=1, d_model=None):
        super().__init__()
        self.num_p = num_p
        self.patch = args.seq_len // num_p
        d_model = args.d_model if d_model is None else d_model
        self.proj = nn.Sequential(nn.Linear(self.patch, d_model, bias=False), nn.Dropout(args.dropout))

    def forward(self, x, x_mark):
        x = torch.cat([x, x_mark], dim=-1).transpose(-1, -2)
        return self.proj(x.reshape(*x.shape[:-1], self.num_p, self.patch))


class ResAttention(nn.Module):
    def __init__(self, attention_dropout=0.1, scale=None, **kwargs):
        super().__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, res=False, attn=None):
        scale = self.scale or 1.0 / sqrt(queries.shape[-1])
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        attention = self.dropout(torch.softmax(scale * scores, dim=-1))
        output = torch.einsum("bhls,bshd->blhd", attention, values)
        return output.contiguous(), attention


class TSMixer(nn.Module):
    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        self.attention = attention
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.n_heads = n_heads

    def forward(self, q, k, v, res=False, attn=None):
        b, query_length, _ = q.shape
        source_length = k.shape[1]
        q = self.q_proj(q).reshape(b, query_length, self.n_heads, -1)
        k = self.k_proj(k).reshape(b, source_length, self.n_heads, -1)
        v = self.v_proj(v).reshape(b, source_length, self.n_heads, -1)
        output, attention = self.attention(q, k, v, res=res, attn=attn)
        return self.out(output.reshape(b, query_length, -1)), attention


def PeriodNorm(x, period_len=6):
    if x.dim() == 3:
        x = x.unsqueeze(-2)
    b, c, n, length = x.shape
    patches = [x[..., period_len - 1 - i: -i + length] for i in range(period_len)]
    mean = torch.stack(patches, dim=-1).mean(-1)
    mean = F.pad(
        mean.reshape(b * c, n, -1), (period_len - 1, 0), mode="replicate"
    ).reshape(b, c, n, -1)
    return (x - mean).squeeze(-2)


class TSEncoder(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        attentions = []
        for layer in self.layers:
            x, attention = layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
            attentions.append(attention)
        return x, attentions


class IntAttention(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, stable_len=8, dropout=0.1,
                 activation="relu", stable=True, enc_in=None, **kwargs):
        super().__init__()
        self.stable = stable
        self.stable_len = stable_len
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        b, c, patches, d_model = x.shape
        values = x.reshape(-1, patches, d_model)
        queries = PeriodNorm(values, self.stable_len) if self.stable else values
        output = self.attention(queries, queries, values)[0].reshape(b, c, patches, d_model)
        x = x + self.dropout(output)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.fc1(y)))
        y = self.dropout(self.fc2(y))
        return self.norm2(x + y), None


class PatchSampling(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu",
                 in_p=30, out_p=4, stable=False, stable_len=8):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_p, out_p, 1, bias=False)
        self.conv2 = nn.Conv1d(out_p + 1, out_p, 1, bias=False)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        b, c, patches, d_model = x.shape
        values = x.reshape(-1, patches, d_model)
        output = self.conv1(values)
        output = self.conv2(torch.cat([output, values.mean(-2, keepdim=True)], dim=-2)) + output
        output = self.attention(output, values, values)[0] + self.dropout(output)
        x = self.norm1(output.reshape(b, c, -1, d_model))
        y = self.dropout(self.activation(self.fc1(x)))
        y = self.dropout(self.fc2(y))
        return self.norm2(x + y), None


class CointAttention(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, axial=True, stable_len=8,
                 dropout=0.1, activation="relu", stable=True, enc_in=None, **kwargs):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.axial = axial
        self.attention1 = attention
        self.attention2 = copy.deepcopy(attention)
        self.num_rc = math.ceil((enc_in + 4) ** 0.5)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def _axial_attention(self, x):
        b, channels, patches, d_model = x.shape
        square_channels = self.num_rc ** 2
        values = x.permute(0, 2, 1, 3).reshape(b * patches, channels, d_model)
        values = F.pad(values, (0, 0, 0, square_channels - channels))
        values = values.reshape(b * patches, self.num_rc, self.num_rc, d_model)
        rows = values.reshape(-1, self.num_rc, d_model)
        rows = self.attention1(rows, rows, rows)[0]
        columns = rows.reshape(b * patches, self.num_rc, self.num_rc, d_model)
        columns = columns.transpose(1, 2).reshape(-1, self.num_rc, d_model)
        columns = self.attention2(columns, columns, columns)[0] + columns
        values = columns.reshape(b, patches, self.num_rc, self.num_rc, d_model)
        values = values.transpose(2, 3).reshape(b, patches, square_channels, d_model)
        return values[:, :, :channels].permute(0, 2, 1, 3)

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        if self.axial:
            output = self._axial_attention(x)
        else:
            b, channels, patches, d_model = x.shape
            values = x.permute(0, 2, 1, 3).reshape(b * patches, channels, d_model)
            output = self.attention1(values, values, values)[0]
            output = output.reshape(b, patches, channels, d_model).permute(0, 2, 1, 3)
        x = x + self.dropout(output)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.fc1(y)))
        y = self.dropout(self.fc2(y))
        return self.norm2(x + y), None


class TimeBridgeBackbone(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.c_in = configs.enc_in
        self.num_p = configs.seq_len // configs.period
        configs.num_p = self.num_p if configs.num_p is None else configs.num_p
        self.embedding = PatchEmbed(configs, num_p=self.num_p)
        mixer = lambda: TSMixer(
            ResAttention(attention_dropout=configs.attn_dropout),
            configs.d_model,
            configs.n_heads,
        )
        integrated = [
            IntAttention(
                mixer(), configs.d_model, configs.d_ff, dropout=configs.dropout,
                stable_len=configs.stable_len, activation=configs.activation,
                stable=True, enc_in=self.c_in,
            )
            for _ in range(configs.ia_layers)
        ]
        sampling = [
            PatchSampling(
                mixer(), configs.d_model, configs.d_ff, dropout=configs.dropout,
                activation=configs.activation,
                in_p=self.num_p if index == 0 else configs.num_p,
                out_p=configs.num_p,
            )
            for index in range(configs.pd_layers)
        ]
        cointegrated = [
            CointAttention(
                mixer(), configs.d_model, configs.d_ff, dropout=configs.dropout,
                activation=configs.activation, stable=False, enc_in=self.c_in,
                stable_len=configs.stable_len,
            )
            for _ in range(configs.ca_layers)
        ]
        self.encoder = TSEncoder([*integrated, *sampling, *cointegrated])

    def forward(self, x_enc, x_mark_enc=None, mask=None):
        if x_mark_enc is None:
            x_mark_enc = x_enc.new_zeros(*x_enc.shape[:-1], 4)
        mean = x_enc.mean(1, keepdim=True).detach()
        std = x_enc.std(1, keepdim=True, unbiased=False).detach()
        x_enc = (x_enc - mean) / (std + 1e-5)
        encoded = self.embedding(x_enc, x_mark_enc)
        return self.encoder(encoded)[0][:, : self.c_in]


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.feature_type = getattr(configs, "feature_type", "curve")
        self.cycle_count = int(configs.early_cycle_threshold)
        self.curve_length = int(configs.charge_discharge_length)
        self.input_channels = int(configs.enc_in) if self.feature_type == "extracted_features" else 3 * self.curve_length
        backbone_config = SimpleNamespace(
            enc_in=self.input_channels + 1,
            period=10,
            seq_len=self.cycle_count,
            num_p=None,
            d_model=int(configs.d_model),
            d_ff=int(configs.d_ff),
            n_heads=int(configs.n_heads),
            attn_dropout=float(configs.dropout),
            dropout=float(configs.dropout),
            stable_len=6,
            ia_layers=max(1, min(int(configs.e_layers), 2)),
            pd_layers=1,
            ca_layers=1,
            activation=configs.activation,
        )
        self.backbone = TimeBridgeBackbone(backbone_config)
        self.life_head = nn.Linear(backbone_config.d_model, 1)

    def _adapt_input(self, x, mask):
        if x.dim() == 4:
            b, cycles, channels, length = x.shape
            if channels < 3:
                x = torch.cat([x, x.new_zeros(b, cycles, 3 - channels, length)], dim=2)
            x = x[:, :, :3]
            if length != self.curve_length:
                x = F.interpolate(
                    x.reshape(b * cycles, 3, length),
                    size=self.curve_length,
                    mode="linear",
                    align_corners=False,
                ).reshape(b, cycles, 3, self.curve_length)
            x = x.flatten(2)
        elif x.dim() != 3:
            raise ValueError(f"Unsupported input shape: {tuple(x.shape)}")

        if x.size(-1) != self.input_channels:
            x = x[..., : self.input_channels]
            if x.size(-1) < self.input_channels:
                x = F.pad(x, (0, self.input_channels - x.size(-1)))
        x = x[:, : self.cycle_count]
        mask = mask[:, : self.cycle_count]
        if x.size(1) < self.cycle_count:
            pad = self.cycle_count - x.size(1)
            x = F.pad(x, (0, 0, 0, pad))
            mask = F.pad(mask, (0, pad))
        mask = mask.to(x.dtype)
        return torch.cat([x * mask.unsqueeze(-1), mask.unsqueeze(-1)], dim=-1), mask

    def forward(self, cycle_curve_data, curve_attn_mask, return_embedding=False):
        x, mask = self._adapt_input(cycle_curve_data, curve_attn_mask)
        encoded = self.backbone(x, mask=mask)
        embedding = encoded.mean(dim=(1, 2))
        prediction = self.life_head(embedding)
        if return_embedding:
            return prediction, embedding
        return prediction
