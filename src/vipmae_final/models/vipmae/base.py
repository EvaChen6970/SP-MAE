from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from vipmae_final.models.vipmae.blocks import _ConvGN, _FPNBlock


class BaseProteomicsModel(nn.Module):
    """Shared proteomics encoder-decoder base."""

    def __init__(self, sp_channels=31, dim=256, depth=6, heads=8,
                 he_feature_dim=1536, sp_feature_dim=512, max_grid=32):
        super().__init__()
        self.sp_channels, self.dim, self.max_grid = sp_channels, dim, max_grid
        self.modality = nn.Parameter(torch.zeros(2, 1, 1, dim))
        self.position = nn.Parameter(torch.zeros(1, max_grid * max_grid, dim))
        self.biomarker_queries = nn.Parameter(torch.zeros(1, sp_channels, dim))
        self.he_token_proj = nn.Sequential(nn.LayerNorm(he_feature_dim), nn.Linear(he_feature_dim, dim))
        self.sp_token_proj = nn.Sequential(nn.LayerNorm(sp_feature_dim), nn.Linear(sp_feature_dim, dim))
        self.mask_proj = nn.Linear(sp_channels, dim, bias=False)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.memory_norm = nn.LayerNorm(dim)
        self.fusion_gate = nn.Sequential(
            nn.Linear(dim * 3, dim), nn.GELU(), nn.Linear(dim, dim), nn.Sigmoid(),
        )
        self.query_norm = nn.LayerNorm(dim)
        self.query_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.query_ffn = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim),
        )
        self.query_gamma = nn.Linear(dim, dim // 4)
        self.query_beta = nn.Linear(dim, dim // 4)

        c1, c2, c3 = dim // 4, dim // 2, dim * 3 // 4
        self.he0 = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1), nn.GroupNorm(min(8, c1), c1), nn.GELU(),
        )
        self.he1 = _ConvGN(c1, c1, stride=2)
        self.he2 = _ConvGN(c1, c2, stride=2)
        self.he3 = _ConvGN(c2, c3, stride=2)
        self.fpn3 = _FPNBlock(dim, c3, c3)
        self.fpn2 = _FPNBlock(c3, c2, c2)
        self.fpn1 = _FPNBlock(c2, c1, c1)
        self.fpn0 = _ConvGN(c1 * 2, c1)
        self.output_shared = nn.Conv2d(c1, c1, 3, padding=1)

    def _position(self, gh, gw, reference=None):
        if gh > self.max_grid or gw > self.max_grid:
            raise ValueError(f"Token grid {gh}x{gw} exceeds max_grid={self.max_grid}")
        pos = self.position.reshape(1, self.max_grid, self.max_grid, self.dim).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, (gh, gw), mode="bicubic", align_corners=False)
        return pos.flatten(2).transpose(1, 2)

    def _grid(self, features, projection, name):
        if features is None:
            raise ValueError(f"{name} features are required")
        if features.ndim == 3:
            b, n, c = features.shape
            side = math.isqrt(n)
            if side * side != n:
                raise ValueError(f"{name} token count {n} is not a square grid")
            features = features.reshape(b, side, side, c)
        elif features.ndim == 4:
            if features.shape[-1] == projection[0].normalized_shape[0]:
                pass
            elif features.shape[1] == projection[0].normalized_shape[0]:
                features = features.permute(0, 2, 3, 1)
            else:
                raise ValueError(f"Unexpected {name} feature shape {tuple(features.shape)}")
        else:
            raise ValueError(f"Unexpected {name} feature rank {features.ndim}")
        return projection(features), tuple(features.shape[1:3])
