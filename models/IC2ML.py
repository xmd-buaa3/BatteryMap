import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        branch_channels = out_channels // 4
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(branch_channels),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(branch_channels, branch_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.BatchNorm2d(branch_channels),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(branch_channels, branch_channels, kernel_size=5, padding=2),
            nn.GELU(),
            nn.BatchNorm2d(branch_channels),
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, branch_channels, kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(branch_channels),
        )

    def forward(self, x):
        return torch.cat(
            [self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)],
            dim=1,
        )


class CrossAttention(nn.Module):
    def __init__(self, d_ff):
        super().__init__()
        self.query = nn.Linear(d_ff, d_ff)
        self.key = nn.Linear(d_ff, d_ff)
        self.value = nn.Linear(d_ff, d_ff)
        self.scale = d_ff ** -0.5

    def forward(self, context_features, cnn_features):
        q = self.query(context_features).unsqueeze(1)
        k = self.key(cnn_features).unsqueeze(1)
        v = self.value(cnn_features).unsqueeze(1)
        attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) * self.scale, dim=-1)
        return torch.bmm(attn, v).squeeze(1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.dropout(x + self.pe[: x.size(1)])


class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.context = int(args.context)
        self.feature_type = getattr(args, "feature_type", "curve")
        self.curve_length = int(args.charge_discharge_length)
        self.input_dim = int(args.enc_in) if self.feature_type == "extracted_features" else 3 * self.curve_length
        d_ff = int(args.d_ff)
        dropout = float(args.dropout)

        self.intra_embedding = nn.Sequential(
            nn.Linear(self.input_dim, d_ff // 2),
            nn.GELU(),
            nn.LayerNorm(d_ff // 2),
            nn.Linear(d_ff // 2, d_ff),
            nn.LayerNorm(d_ff),
        )
        self.intercycle_attention = nn.MultiheadAttention(
            embed_dim=d_ff, num_heads=2, dropout=dropout, batch_first=True
        )
        self.pos_embedding = PositionalEncoding(d_ff, dropout=dropout, max_len=self.context)
        self.norm1 = nn.LayerNorm(d_ff)
        self.flatten_processor = nn.Sequential(
            nn.Linear(self.context * d_ff, d_ff),
            nn.GELU(),
            nn.LayerNorm(d_ff),
        )
        self.intraintercycle_embedding = nn.Sequential(
            InceptionBlock(1, 64),
            nn.MaxPool2d(kernel_size=2, stride=1),
            InceptionBlock(64, 128),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.cnn_projection = nn.Linear(128, d_ff)
        self.cross_attention = CrossAttention(d_ff)
        self.RUL_predictor = nn.Sequential(
            nn.Linear(d_ff, d_ff // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff // 2, 1),
        )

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

        if x.size(-1) != self.input_dim:
            x = x[..., : self.input_dim]
            if x.size(-1) < self.input_dim:
                x = F.pad(x, (0, self.input_dim - x.size(-1)))

        x = x[:, : self.context]
        mask = mask[:, : self.context]
        if x.size(1) < self.context:
            pad = self.context - x.size(1)
            x = F.pad(x, (0, 0, 0, pad))
            mask = F.pad(mask, (0, pad))
        return x, mask

    def forward(self, cycle_curve_data, curve_attn_mask, return_embedding=False):
        capacity_increment, capacity_mask = self._adapt_input(cycle_curve_data, curve_attn_mask)
        valid = capacity_mask.to(capacity_increment.dtype).unsqueeze(-1)

        x = self.intra_embedding(capacity_increment) * valid
        x = self.pos_embedding(x)
        attn_output, _ = self.intercycle_attention(
            x, x, x, key_padding_mask=capacity_mask <= 0
        )
        x = self.norm1(x + attn_output) * valid
        context_features = self.flatten_processor(x.reshape(x.size(0), -1))

        cnn_input = (capacity_increment * valid).unsqueeze(1)
        cnn_features = self.intraintercycle_embedding(cnn_input).flatten(1)
        cnn_features = self.cnn_projection(cnn_features)

        embedding = self.cross_attention(context_features, cnn_features)
        prediction = self.RUL_predictor(embedding)
        if return_embedding:
            return prediction, embedding
        return prediction
