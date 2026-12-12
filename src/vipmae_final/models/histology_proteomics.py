from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from vipmae_final.models.vipmae.blocks import _ConvGN, _FPNBlock
from vipmae_final.models.vipmae.base import BaseProteomicsModel


class ResidualRefine(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            _ConvGN(channels, channels),
            _ConvGN(channels, channels),
        )

    def forward(self, x):
        return x + self.body(x)


class HistologyProteomicsModel(BaseProteomicsModel):
    """Histology-proteomics decoder with an additional DAPI input channel."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Keep UNI2-h on RGB while allowing the decoder to consume DAPI as a fourth input channel.
        old = self.he0[0]
        new = torch.nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
        with torch.no_grad():
            new.weight[:, :3].copy_(old.weight)
            new.weight[:, 3:].zero_()
            if old.bias is not None:
                new.bias.copy_(old.bias)
        self.he0[0] = new
        dim = self.dim
        c1, c2, c3 = dim // 4, dim // 2, dim * 3 // 4
        wide1, wide2, wide3 = dim // 2, dim, dim * 3 // 2
        self.fpn3 = _FPNBlock(dim, c3, wide3)
        self.fpn2 = _FPNBlock(wide3, c2, wide2)
        self.fpn1 = _FPNBlock(wide2, c1, wide1)
        self.up224 = nn.Sequential(
            nn.Conv2d(wide1, wide1 * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.GELU(),
        )
        self.h0_proj = nn.Conv2d(c1, wide1, 1)
        self.detail_gate = nn.Sequential(
            nn.Conv2d(wide1 * 2, wide1, 1),
            nn.GELU(),
            nn.Conv2d(wide1, wide1, 1),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(ResidualRefine(wide1), ResidualRefine(wide1))
        self.output_shared = nn.Conv2d(wide1, wide1, 3, padding=1)
        self.query_mod_proj = nn.Linear(c1, wide1)
        hidden = max(wide1 // 2, 16)
        self.marker_head = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(wide1, hidden, 3, padding=1),
                nn.GroupNorm(min(8, hidden), hidden),
                nn.GELU(),
                nn.Conv2d(hidden, hidden, 3, padding=1),
                nn.GroupNorm(min(8, hidden), hidden),
                nn.GELU(),
                nn.Conv2d(hidden, 1, 3, padding=1),
            ) for _ in range(self.sp_channels)
        ])

    def forward(self, he, sp_in=None, channel_mask=None, he_features=None,
                sp_features=None, return_logits=False, ablation="full"):
        if ablation not in {"full", "no_gate", "no_query_attention", "no_query_modulation"}:
            raise ValueError(f"Unknown inference ablation: {ablation}")
        b, _, h, w = he.shape
        if channel_mask is None:
            channel_mask = torch.ones(b, self.sp_channels, device=he.device, dtype=torch.bool)
        ht, (hh, hw) = self._grid(he_features, self.he_token_proj, "H&E")
        st, (sh, sw) = self._grid(sp_features, self.sp_token_proj, "SP")
        he_tokens, sp_tokens = ht.flatten(1, 2), st.flatten(1, 2)
        he_tokens = he_tokens + self._position(hh, hw, he_tokens) + self.modality[0]
        sp_tokens = sp_tokens + self._position(sh, sw, sp_tokens) + self.modality[1]
        context = self.mask_proj(channel_mask.to(he_tokens.dtype)).unsqueeze(1)
        tokens = self.encoder(torch.cat([he_tokens + context, sp_tokens + context], 1))
        he_encoded, sp_encoded = tokens.split([he_tokens.shape[1], sp_tokens.shape[1]], 1)
        sp_grid = sp_encoded.transpose(1, 2).reshape(b, self.dim, sh, sw)
        sp_aligned = F.interpolate(sp_grid, (hh, hw), mode="bilinear", align_corners=False)
        sp_aligned = sp_aligned.flatten(2).transpose(1, 2)
        gate = self.fusion_gate(torch.cat([he_encoded, sp_aligned, he_encoded - sp_aligned], -1))
        if ablation == "no_gate":
            gate = torch.zeros_like(gate)
        memory = self.memory_norm(he_encoded + gate * sp_aligned)
        q = self.biomarker_queries.expand(b, -1, -1)
        if ablation != "no_query_attention":
            q = q + self.query_attention(self.query_norm(q), tokens, tokens, need_weights=False)[0]
        q = q + self.query_ffn(q)
        gamma = .5 * torch.tanh(self.query_gamma(q))
        beta = .5 * torch.tanh(self.query_beta(q))
        if ablation == "no_query_modulation":
            gamma = torch.zeros_like(gamma)
            beta = torch.zeros_like(beta)
        h0 = self.he0(he)
        h1 = self.he1(h0)
        h2 = self.he2(h1)
        h3 = self.he3(h2)
        x = memory.transpose(1, 2).reshape(b, self.dim, hh, hw)
        x = self.fpn3(x, h3)
        x = self.fpn2(x, h2)
        x = self.fpn1(x, h1)
        x = self.up224(x)
        detail = self.h0_proj(h0)
        x = x + self.detail_gate(torch.cat([x, detail], dim=1)) * detail
        x = self.refine(x)
        shared = self.output_shared(x)
        marker_features = shared[:, None] * (1 + self.query_mod_proj(gamma)[:, :, :, None, None]) + self.query_mod_proj(beta)[:, :, :, None, None]
        logits = torch.cat([head(marker_features[:, i]) for i, head in enumerate(self.marker_head)], dim=1)
        return logits if return_logits else torch.sigmoid(logits)
