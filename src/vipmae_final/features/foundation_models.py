from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scale


def setup_lora(model, rank, alpha, dropout):
    for p in model.parameters():
        p.requires_grad_(False)
    names = []
    if rank:
        for i, block in enumerate(model.blocks):
            block.attn.qkv = LoRALinear(block.attn.qkv, rank, alpha, dropout)
            names.append(f"blocks.{i}.attn.qkv")
    return names


def load_virtues(args, device, marker_names):
    sys.path.insert(0, args.vipmae_repo)
    sys.path.insert(0, args.virtues_root)
    from extract_virtues_features import build_model, read_map
    from virtues.utils.utils import load_marker_embedding_dict, load_marker_embeddings
    marker_map = read_map(args.marker_map)
    embedding_dict = load_marker_embedding_dict(args.marker_embeddings)
    missing = [n for n in marker_names if n not in marker_map or marker_map[n] not in embedding_dict]
    if missing:
        raise ValueError(f"VirTues mapping/embedding missing markers: {missing}")
    embeddings = load_marker_embeddings(args.marker_embeddings).to(device)
    channel_ids = torch.tensor([embedding_dict[marker_map[n]] for n in marker_names],
                               dtype=torch.long, device=device)
    cfg = SimpleNamespace(virtues_root=args.virtues_root, config=args.virtues_config,
                          weights=args.virtues_weights, cache_dir=args.virtues_cache)
    model = build_model(cfg, embeddings, device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, channel_ids

def load_uni2h(args, device):
    try:
        import timm
        from timm.layers import SwiGLUPacked
    except ImportError as exc:
        raise RuntimeError("timm with SwiGLUPacked is required for UNI2-h") from exc
    state = torch.load(args.uni2h_checkpoint, map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        for key in ("state_dict", "model", "teacher", "student"):
            if isinstance(state.get(key), dict):
                state = state[key]
                break
    model = timm.create_model(
        "vit_giant_patch14_224", img_size=224, patch_size=14, depth=24,
        num_heads=24, drop_path_rate=0.0, init_values=1e-5, embed_dim=1536,
        mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
        mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU, reg_tokens=8,
        global_pool="", pretrained=False, dynamic_img_size=False,
    )
    result = model.load_state_dict(state, strict=False)
    if len(result.missing_keys) > 0 or len(result.unexpected_keys) > 0:
        print(json.dumps({"uni2h_missing": len(result.missing_keys),
                          "uni2h_unexpected": len(result.unexpected_keys)}), flush=True)
    model = model.to(device).eval()
    lora_targets = setup_lora(model, args.lora_rank, args.lora_alpha, args.lora_dropout)
    # LoRA modules are created after the pretrained model reaches its device.
    # Move their newly created parameters as well as the frozen base weights.
    model = model.to(device).eval()
    return model, lora_targets


def extract_uni2h(model, he, device, train_lora):
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    x = (he.to(device, non_blocking=True) - mean) / std
    grad_context = torch.enable_grad() if train_lora else torch.no_grad()
    with grad_context, torch.autocast(device_type="cuda", enabled=device.type == "cuda", dtype=torch.float16):
        tokens = model.forward_features(x)
        if tokens.ndim != 3 or tokens.shape[2] != 1536:
            raise ValueError(f"UNI2-h expected 3D features with dim 1536; got {tuple(tokens.shape)}")
        # The installed UNI2-h timm model returns CLS + 8 registers + 256 patches.
        if tokens.shape[1] == 265:
            tokens = tokens[:, 9:, :]
        elif tokens.shape[1] != 256:
            raise ValueError(f"UNI2-h expected 256 spatial tokens or 264 total tokens; got {tuple(tokens.shape)}")
    return tokens.float()
