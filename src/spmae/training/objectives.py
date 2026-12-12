from __future__ import annotations

import numpy as np
import torch

def safe_pcc(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    finite = np.isfinite(a) & np.isfinite(b)
    if finite.sum() < 2:
        return 0.0
    a, b = a[finite], b[finite]
    a -= a.mean(); b -= b.mean()
    denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return 0.0 if (not np.isfinite(denom) or denom <= 1e-10) else float(np.dot(a, b) / denom)


def gradient_loss(pred, target, masked, weights):
    dxp, dxt = pred[..., :, 1:] - pred[..., :, :-1], target[..., :, 1:] - target[..., :, :-1]
    dyp, dyt = pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :]
    m = masked[:, :, None, None].float(); w = weights[None, :, None, None]
    mx, my = m, m
    denom = m.sum().clamp_min(1) * target.shape[-1] * target.shape[-2]
    return ((dxp - dxt).abs() * mx * w).sum() / denom + ((dyp - dyt).abs() * my * w).sum() / denom


def loss(logits, target, supervised, weights, edge_lambda=.05):
    selected = supervised.bool()
    m = selected[:, :, None, None].float()
    w = weights[None, :, None, None]
    denom = m.sum().clamp_min(1) * target.shape[-1] * target.shape[-2]
    mse = ((logits - target).pow(2) * m * w).sum() / denom
    return mse + edge_lambda * gradient_loss(logits, target, selected, weights), mse
