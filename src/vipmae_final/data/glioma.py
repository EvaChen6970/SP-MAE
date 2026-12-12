#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
import zarr

from vipmae_final.training import runner_base as runner

ROOT = Path(os.environ.get("VIPMAE_GLIOMA_ROOT", "data/glioma"))
MANIFEST = Path(os.environ.get("VIPMAE_GLIOMA_MANIFEST", str(ROOT / "manifest.json")))
BM_ROOT = Path(os.environ.get("VIPMAE_BM_ROOT", "cache/empty_bm"))
CRC_ROOT = Path(os.environ.get("VIPMAE_CRC_ROOT", "cache/empty_crc"))
CRC_MANIFEST = Path(os.environ.get("VIPMAE_CRC_MANIFEST", "cache/empty_crc_manifest.json"))
PATCH = 224
PANEL = ["DAPI/Hoechst", "CD45", "CD3", "CD4", "CD8",
         "CA9", "CD11C", "CD14", "CD163", "CD1C", "CD279", "CD31", "CD44",
         "CD69", "CD90", "CHI3L1", "DCX", "EGFR", "FN1", "GAP43", "GFAP",
         "GLUT1", "HLA-DR", "KI67", "MAP2", "NDRG1", "NEUN", "OLIG2", "P53",
         "PDGFRA", "PDPN", "PLP1", "S100B", "SOX10", "SOX2", "SOX4", "VIM",
         "APOD", "APOE", "AQP4", "BCAN"]
VISIBLE_FIXED = ["CD45", "CD3", "CD4", "CD8"]
ALL_ITEMS = []
TRAIN_ITEMS, VAL_ITEMS, TEST_ITEMS = [], [], []
STATS = None
SOURCE_MAPS = {}
ARRAY_CACHE = {}


CACHE_ROOT = Path(os.environ['VIPMAE_PATCH_CACHE']) if os.environ.get('VIPMAE_PATCH_CACHE') else None
CACHE_INDEX = {}
CACHE_ARRAYS = {}
CACHE_CHANNELS = {}


def load_patch_cache(items):
    if CACHE_ROOT is None:
        return
    meta=json.loads((CACHE_ROOT/'metadata.json').read_text())
    if meta['dataset']!='Glioma': raise ValueError('Expected Glioma cache')
    samples={r['sample']:r for r in meta['samples']}
    CACHE_CHANNELS.update(sample_maps([{'sample':name,'channel_names':r['channel_names']} for name,r in samples.items()]))
    CACHE_INDEX.clear()
    with (CACHE_ROOT/'patch_index.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            key=(r['sample'],int(r['x']),int(r['y']))
            if key in CACHE_INDEX: raise ValueError('Duplicate cache coordinate')
            CACHE_INDEX[key]=r
    if len(CACHE_INDEX)!=meta['selected_patch_count'] or set(CACHE_INDEX)!={(r['sample'],int(r['x']),int(r['y'])) for r in items}:
        raise ValueError('Glioma cache coverage mismatch')
    for sample,info in samples.items():
        paths=[(CACHE_ROOT/info[k]).resolve() for k in ('he_file','codex_file')]
        if any(p.parent!=CACHE_ROOT.resolve() or not p.is_file() for p in paths): raise ValueError('Invalid cache path')
        he,sp=[np.load(p,mmap_mode='r',allow_pickle=False) for p in paths]
        n=info['patches']
        if he.shape!=(n,3,PATCH,PATCH) or sp.shape!=(n,len(info['channel_names']),PATCH,PATCH) or he.dtype!=np.uint8 or sp.dtype!=np.uint8:
            raise ValueError(f'Invalid cached array: {sample}')
        CACHE_ARRAYS[sample]=(he,sp)
    for (sample,x,y),r in CACHE_INDEX.items():
        if not 0<=int(r['offset'])<CACHE_ARRAYS[sample][0].shape[0]: raise ValueError('Invalid cache offset')
        if r['he_file']!=samples[sample]['he_file'] or r['codex_file']!=samples[sample]['codex_file']: raise ValueError('Cache file mismatch')
    print(json.dumps({'patch_cache':str(CACHE_ROOT),'patches':len(CACHE_INDEX),'outputs':len(PANEL),'dapi_included':True}),flush=True)


def cached_patch(item):
    r=CACHE_INDEX[(item['sample'],int(item['x']),int(item['y']))]
    he,sp=CACHE_ARRAYS[item['sample']];offset=int(r['offset'])
    indices=[CACHE_CHANNELS[item['sample']][m] for m in PANEL]
    return np.asarray(he[offset]).transpose(1,2,0), np.asarray(sp[offset])[indices]


def norm(x):
    return re.sub(r"[^a-z0-9]+", "", x.lower().split("(")[0])


def load_manifest():
    return json.loads(MANIFEST.read_text())


def build_items(_manifest):
    return ALL_ITEMS


def split_fixed(_items, seed, val_fraction, test_fraction):
    groups = defaultdict(list)
    for item in _items:
        groups[item["sample"]].append(item)
    samples = sorted(groups)
    random.Random(seed).shuffle(samples)
    nv = max(1, round(len(samples) * val_fraction)); nt = max(1, round(len(samples) * test_fraction))
    val, test = set(samples[:nv]), set(samples[nv:nv + nt])
    return ([x for s in samples if s not in val | test for x in groups[s]],
            [x for s in samples if s in val for x in groups[s]],
            [x for s in samples if s in test for x in groups[s]])


def make_items(manifest):
    return [{"kind": "crc", "subset": "Glioma", **row} for row in manifest["datasets"]["Glioma"]["patches"]]


def sample_maps(items):
    maps = {}
    for item in items:
        if item["sample"] in maps:
            continue
        by = defaultdict(list)
        for i, name in enumerate(item["channel_names"]):
            by[norm(name)].append(i)
        mapping = {"DAPI/Hoechst": by["dapi"][0]}
        for marker in PANEL[1:]:
            aliases = {norm(marker)}
            if marker == "VIM": aliases |= {"vim", "vimentin"}
            if marker == "PDPN": aliases |= {"pdpn", "podoplanin"}
            hits = [i for key in aliases for i in by.get(key, [])]
            if not hits:
                raise ValueError(f"{item['sample']}: marker missing {marker}")
            mapping[marker] = hits[0]
        maps[item["sample"]] = mapping
    return maps


def open_codex(path):
    """Return a CYX-like array; use memmap when possible and zarr chunks for LZW TIFF."""
    path = str(path)
    if path in ARRAY_CACHE:
        return ARRAY_CACHE[path]
    try:
        arr = tifffile.memmap(path)
    except ValueError:
        tif = tifffile.TiffFile(path)
        zref = tif.aszarr(series=0)
        group = zarr.open(zref, mode="r")
        arr = group["0"] if hasattr(group, "keys") and "0" in group else group
    if getattr(arr, "ndim", 0) == 4:
        arr = arr.reshape((-1, arr.shape[-2], arr.shape[-1]))
    if getattr(arr, "ndim", 0) != 3:
        raise ValueError(f"Expected CYX/GYX CODEX array, got {getattr(arr, 'shape', None)}: {path}")
    ARRAY_CACHE[path] = arr
    return arr


def compute_full_stats(items, maps, progress_every=250):
    stats = {}
    for sample in sorted(maps):
        rows = [x for x in items if x["sample"] == sample]
        arr = open_codex(rows[0]["codex_path"])
        sums = np.zeros(len(PANEL), np.float64); sums2 = np.zeros(len(PANEL), np.float64)
        hist = np.zeros((len(PANEL), 256), np.int64)
        count = 0
        for n, row in enumerate(rows, 1):
            y, x = int(row["y"]), int(row["x"])
            crop = np.asarray(arr[:, y:y + PATCH, x:x + PATCH], dtype=np.uint8)
            raw = crop[[maps[sample][m] for m in PANEL]]
            flat = raw.reshape(len(PANEL), -1)
            sums += flat.sum(axis=1); sums2 += np.square(flat, dtype=np.float64).sum(axis=1)
            for c in range(len(PANEL)): hist[c] += np.bincount(flat[c], minlength=256)
            count += flat.shape[1]
            if n == 1 or n % progress_every == 0 or n == len(rows):
                print(json.dumps({"stats_sample": sample, "patches_done": n, "patches_total": len(rows)}), flush=True)
        q = [max(1, int(np.searchsorted(np.cumsum(h) / max(h.sum(), 1), .999))) for h in hist]
        z = np.arange(256, dtype=np.float64) / 255.0 * 1.8 - .9
        mean = (sums / count).tolist(); var = np.maximum(sums2 / count - np.square(sums / count), 1e-6)
        stats[sample] = {"q999_raw_uint8": q, "target_mean": mean, "target_std": np.sqrt(var).tolist(),
                         "pixel_count": int(count), "patch_count": len(rows)}
    return stats


class GliomaDataset(torch.utils.data.Dataset):
    def __init__(self, items, _bm, _maps, stats, virtues_indices, train, seed, **_kwargs):
        self.items, self.stats, self.virtues_indices = items, stats, list(virtues_indices)
        self.train, self.seed, self.epoch = train, seed, 0; self.eval_task = "fixed4"
        self.he_cache = {}; self.codex_cache = {}
    def __len__(self): return len(self.items)
    def set_epoch(self, epoch): self.epoch = epoch
    def _mask(self, index):
        rng = np.random.default_rng(self.seed + self.epoch * 1000003 + index * 7919)
        visible = np.zeros(len(PANEL), dtype=bool)
        if not self.train:
            if self.eval_task == "he_dapi": visible[0] = True
            else: visible[np.asarray(self.virtues_indices)[:int(self.eval_task.removeprefix("fixed"))]] = True
            return visible
        n = int(rng.choice([4, 8, 12]))
        visible[rng.choice(np.asarray(self.virtues_indices), size=n, replace=False)] = True
        return visible
    def _read(self, item):
        if CACHE_ROOT is not None:
            he,raw=cached_patch(item)
        else:
            x,y=int(item['x']),int(item['y'])
            he=tifffile.memmap(item['he_path'])[y:y+PATCH,x:x+PATCH,:3]
            raw=open_codex(item['codex_path'])[[SOURCE_MAPS[item['sample']][m] for m in PANEL],y:y+PATCH,x:x+PATCH]
        return he,raw,np.ones(len(PANEL),dtype=bool),{'sample':item['sample'],'x':int(item['x']),'y':int(item['y'])}

    def __getitem__(self, index):
        item = self.items[index]; sample = item["sample"]
        local_stats = self.stats.get("sample_statistics", self.stats).get(sample)
        if local_stats is None and "q999_by_subset" in self.stats:
            local_stats = {"q999_raw_uint8": self.stats["q999_by_subset"].get("Glioma", [255] * len(PANEL)), "target_mean": [0.] * len(PANEL), "target_std": [1.] * len(PANEL)}
        if local_stats is None:
            raise KeyError(f"Missing full target statistics for sample {sample}")
        y, x = int(item["y"]), int(item["x"])
        if CACHE_ROOT is not None:
            he, raw = cached_patch(item)
            he = np.asarray(he, dtype=np.float32) / 255.0
            raw = np.asarray(raw, dtype=np.float32)
        else:
            he = tifffile.memmap(item["he_path"]); codex = open_codex(item["codex_path"])
            he = np.asarray(he[y:y + PATCH, x:x + PATCH, :3], dtype=np.float32) / 255.0
            raw = np.asarray(codex[[SOURCE_MAPS[sample][m] for m in PANEL], y:y + PATCH, x:x + PATCH], dtype=np.float32)
        q = np.asarray(local_stats["q999_raw_uint8"], np.float32)
        scaled = np.clip(raw / np.maximum(q[:, None, None], 1), 0, 1) * 255.0
        if self.train:
            rng = np.random.default_rng(self.seed + self.epoch * 1000003 + index)
            he = np.clip(he * rng.uniform(.9, 1.1) + rng.uniform(-.04, .04), 0, 1)
            if rng.random() < .5: he = np.ascontiguousarray(he[:, ::-1]); scaled = np.ascontiguousarray(scaled[:, :, ::-1])
        visible = self._mask(index); dapi = scaled[0] / 255.0 if visible[0] else np.zeros((PATCH, PATCH), np.float32)
        target = scaled / 255.0 * 1.8 - .9
        supervised = ~visible; supervised[0] = False if visible[0] else supervised[0]
        codex_in = scaled[self.virtues_indices].astype(np.uint8)
        return {"he": torch.from_numpy(np.concatenate([np.moveaxis(he, -1, 0), dapi[None]], 0).astype(np.float32)),
                "codex": torch.from_numpy(codex_in), "visible": torch.from_numpy(visible),
                "visible_virtues": torch.from_numpy(visible[self.virtues_indices]),
                "q999_virtues": torch.full((len(self.virtues_indices),), 255.0),
                "target": torch.from_numpy(target.astype(np.float32)), "supervised": torch.from_numpy(supervised),
                "sample": sample, "subset": "Glioma", "x": x, "y": y}


def estimate_stats(_items, _bm, _maps, out_path, _seed, **_kwargs):
    q = np.mean([v["q999_raw_uint8"] for v in STATS.values()], axis=0).astype(int).tolist()
    mu = np.mean([v["target_mean"] for v in STATS.values()], axis=0).tolist()
    sd = np.mean([v["target_std"] for v in STATS.values()], axis=0).tolist()
    summary = {"panel": PANEL, "q999_by_subset": {"Glioma": q},
        "target_mean_by_subset": {"Glioma": mu}, "target_std_by_subset": {"Glioma": sd},
        "marker_weights": [1.] * len(PANEL), "loss_weighting": "unweighted",
        "sample_statistics": STATS}
    Path(out_path).write_text(json.dumps(summary, indent=2))
    return summary


LOSS_WEIGHTS = None

def weighted_mse_pcc(logits, target, supervised, _weights, pcc_lambda=0.10):
    mask = supervised.bool()
    m = mask[:, :, None, None].to(logits.dtype)
    weights = LOSS_WEIGHTS.to(logits.device, logits.dtype) if LOSS_WEIGHTS is not None else torch.ones(logits.shape[1], device=logits.device, dtype=logits.dtype)
    denom = (mask.to(logits.dtype) * weights[None, :]).sum().clamp_min(1.) * target.shape[-2] * target.shape[-1]
    mse = ((logits - target).square() * m * weights[None, :, None, None]).sum() / denom
    pred_flat = logits.flatten(2); target_flat = target.flatten(2)
    pred_c = pred_flat - pred_flat.mean(dim=-1, keepdim=True)
    target_c = target_flat - target_flat.mean(dim=-1, keepdim=True)
    corr = (pred_c * target_c).sum(dim=-1) / torch.sqrt((pred_c.square().sum(dim=-1) * target_c.square().sum(dim=-1)).clamp_min(1e-12))
    corr = torch.nan_to_num(corr, nan=0.0).clamp(-1.0, 1.0)
    pcc_loss = ((1.0 - corr) * mask.to(corr.dtype) * weights[None, :]).sum() / (mask.to(corr.dtype) * weights[None, :]).sum().clamp_min(1.)
    return mse + pcc_lambda * pcc_loss, mse

def resolve_virtues(args):
    runner.PANEL = PANEL
    runner.ALIASES.update({"vim": ["vim", "vimentin"], "vimentin": ["vim", "vimentin"],
                           "pdpn": ["pdpn", "podoplanin"], "podoplanin": ["pdpn", "podoplanin"]})
    return ORIGINAL_RESOLVER(args)


def main():
    global ALL_ITEMS, TRAIN_ITEMS, VAL_ITEMS, TEST_ITEMS, STATS, SOURCE_MAPS, ORIGINAL_RESOLVER
    manifest = load_manifest(); ALL_ITEMS = make_items(manifest); SOURCE_MAPS = sample_maps(ALL_ITEMS)
    load_patch_cache(ALL_ITEMS)
    if '--resume' in sys.argv:
        checkpoint_path=Path(sys.argv[sys.argv.index('--resume')+1])
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        cfg=checkpoint['config']
        if cfg['panel']!=PANEL: raise ValueError('Checkpoint panel/order mismatch')
        if '--seed' not in sys.argv: sys.argv.extend(['--seed',str(cfg['seed'])])
        seed=int(sys.argv[sys.argv.index('--seed')+1])
        vf=float(sys.argv[sys.argv.index('--val-fraction')+1]) if '--val-fraction' in sys.argv else .1
        tf=float(sys.argv[sys.argv.index('--test-fraction')+1]) if '--test-fraction' in sys.argv else .2
        groups=split_fixed(ALL_ITEMS,seed,vf,tf)
        for name,rows in zip(('train','validation','test'),groups):
            if sorted({r['sample'] for r in rows})!=cfg[name+'_samples'] or len(rows)!=cfg[name+'_patches']:
                raise ValueError('Resume split mismatch: '+name)
        stats=json.loads((checkpoint_path.parent/'train_stats.json').read_text())
        if stats['panel']!=PANEL or set(stats['sample_statistics'])!=set(SOURCE_MAPS): raise ValueError('Resume calibration mismatch')
        manifest.setdefault('metadata',{}).update(training_panel=PANEL,target_statistics_by_sample=stats['sample_statistics'])
        print(json.dumps({'event':'resume_checked','checkpoint':str(checkpoint_path),'epoch':checkpoint['epoch'],'next_epoch':checkpoint['epoch']+1,'optimizer_saved':'optimizer' in checkpoint}),flush=True)
        del checkpoint
    meta = manifest.setdefault("metadata", {})
    if meta.get("training_panel") == PANEL and set(meta.get("target_statistics_by_sample", {})) == set(SOURCE_MAPS):
        STATS = meta["target_statistics_by_sample"]
        print(json.dumps({"stats_reused_from_manifest": True, "samples": len(STATS),
                          "total_patches": sum(x["patch_count"] for x in STATS.values())}), flush=True)
    else:
        STATS = compute_full_stats(ALL_ITEMS, SOURCE_MAPS)
        meta["target_statistics_by_sample"] = STATS
        meta["training_panel"] = PANEL
        meta["training_visible_marker_sets"] = {"fixed4": VISIBLE_FIXED, "fixed8": VISIBLE_FIXED + PANEL[5:9], "fixed12": VISIBLE_FIXED + PANEL[5:13]}
        MANIFEST.write_text(json.dumps(manifest, indent=2))
    TRAIN_ITEMS, VAL_ITEMS, TEST_ITEMS = split_fixed(ALL_ITEMS, 20261108, .1, .1)
    runner.PANEL = PANEL; runner.CRC_ROOT = CRC_ROOT; runner.CRC_MANIFEST = CRC_MANIFEST; runner.BM_ROOT = BM_ROOT
    CRC_ROOT.mkdir(exist_ok=True); BM_ROOT.mkdir(exist_ok=True); CRC_MANIFEST.write_text(json.dumps({"metadata":{"source_pixel_size_um":.5,"target_pixel_size_um":.5},"subsets":{}})); (BM_ROOT/"manifest.json").write_text("{}")
    runner.load_maps = lambda *args, **kwargs: {"Glioma": SOURCE_MAPS[next(iter(SOURCE_MAPS))]}
    runner.build_crc_items = build_items; runner.build_bm_items = lambda _m: []; runner.split_by_sample = split_fixed; runner.MultiPatchDataset = GliomaDataset
    runner.estimate_stats = estimate_stats
    ORIGINAL_RESOLVER = runner.resolve_virtues_markers; runner.resolve_virtues_markers = resolve_virtues
    from vipmae_final.training import objectives as loss_module
    global LOSS_WEIGHTS
    variance = np.mean([np.square(v["target_std"]) for v in STATS.values()], axis=0)
    inv = 1.0 / np.maximum(variance, 1e-6)
    LOSS_WEIGHTS = torch.tensor(np.clip(inv / np.min(inv), 0.25, 4.0), dtype=torch.float32)
    loss_module.loss = weighted_mse_pcc
    runner.DataLoader = torch.utils.data.DataLoader
    if CACHE_ROOT is not None:
        runner.crc_planes = lambda _path: np.zeros((43, 1, 1), dtype=np.uint8)
        runner.read_panel = lambda _path: list(PANEL) + ["H&E", "H&E"]
    init_checkpoint = os.environ.get("VIPMAE_INIT_CHECKPOINT")
    if init_checkpoint and "--init-checkpoint" not in sys.argv and "--resume" not in sys.argv:
        sys.argv += ["--init-checkpoint", init_checkpoint]
    if "--epochs" not in sys.argv: sys.argv += ["--epochs", "5", "--patience", "2"]
    runner.main()


if __name__ == "__main__": main()



