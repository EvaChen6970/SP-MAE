#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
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

ROOT = Path(os.environ.get("VIPMAE_HNSCC_ROOT", "data/hnscc"))
MANIFEST = Path(os.environ.get("VIPMAE_HNSCC_MANIFEST", str(ROOT / "manifest.json")))
BM_ROOT = Path(os.environ.get("VIPMAE_BM_ROOT", "cache/empty_bm"))
CRC_ROOT = Path(os.environ.get("VIPMAE_CRC_ROOT", "cache/empty_crc"))
CRC_MANIFEST = Path(os.environ.get("VIPMAE_CRC_MANIFEST", "cache/empty_crc_manifest.json"))
SOURCE_MANIFEST = MANIFEST
OUTPUT_DIR = None
PATCH = 224
SKIP_SAMPLES = {x for x in os.environ.get("VIPMAE_SKIP_SAMPLES", "").split(",") if x}
STATS_CACHE = Path(os.environ.get("VIPMAE_STATS_CACHE", "cache/hnscc_statistics"))
STATS_CACHE_VERSION = 1
PANEL = ['DAPI/Hoechst', 'aSMA', 'CD11b', 'CD11C', 'CD138', 'CD15', 'CD16', 'CD163', 'CD20', 'CD206', 'CD21', 'CD25', 'CD3', 'CD31', 'CD34', 'CD38', 'CD4', 'CD45', 'CD45RA', 'CD45RO', 'CD56', 'CD68', 'CD69', 'CD73', 'CD8', 'CD90', 'CollagenIV', 'CXCL12', 'EGFR', 'FAP', 'FoxP3', 'GranzymeB', 'HLA-DR', 'ICOS', 'IDO1', 'IL-10', 'Ki67', 'LAG3', 'MMP9', 'PD1', 'PDGFRb', 'PD-L1', 'PDPN', 'Periostin', 'TCRgd', 'Vimentin']
VISIBLE_FIXED = ["CD45", "CD3", "CD4", "CD8"]
ALL_ITEMS = []
TRAIN_ITEMS, VAL_ITEMS, TEST_ITEMS = [], [], []
STATS = None
SOURCE_MAPS = {}
ARRAY_CACHE = {}
PATCH_CACHE_ROOT = Path(os.environ["VIPMAE_PATCH_CACHE"]) if os.environ.get("VIPMAE_PATCH_CACHE") else None
PATCH_CACHE_INDEX = {}
PATCH_CACHE_ARRAYS = {}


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
    return [{"kind": "crc", "subset": "Glioma", **row} for row in manifest["datasets"]["S-BIAD1638"]["patches"] if row["sample"] not in SKIP_SAMPLES]


def sample_maps(items):
    maps = {}
    for item in items:
        if item["sample"] in maps:
            continue
        by = defaultdict(list)
        for i, name in enumerate(item["channel_names"]):
            by[norm(name)].append(i)
        nuclear = [i for key, vals in by.items() if key.startswith("hoechst") or key == "dapi" for i in vals]
        if not nuclear: raise SystemExit("nuclear channel missing")
        mapping = {"DAPI/Hoechst": nuclear[0]}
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


def load_patch_cache():
    if PATCH_CACHE_ROOT is None:
        return
    index_path = PATCH_CACHE_ROOT / "patch_index.csv"
    metadata_path = PATCH_CACHE_ROOT / "metadata.json"
    if not index_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Incomplete patch cache: {PATCH_CACHE_ROOT}")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("status") != "complete":
        raise RuntimeError(f"Patch cache is not complete: {PATCH_CACHE_ROOT}")
    if metadata.get("panel_count") != len(PANEL) or not metadata.get("dapi_included"):
        raise RuntimeError("Patch cache panel does not match the 46-channel DAPI-inclusive model")
    with index_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["sample"], int(row["x"]), int(row["y"]))
            PATCH_CACHE_INDEX[key] = (int(row["offset"]), row["he_file"], row["codex_file"])
    expected = int(metadata.get("selected_patch_count", metadata.get("completed_patches", metadata.get("expected_patches", 0))))
    if len(PATCH_CACHE_INDEX) != expected:
        raise RuntimeError(f"Patch cache index count mismatch: {len(PATCH_CACHE_INDEX)} != {expected}")
    print(json.dumps({"patch_cache": str(PATCH_CACHE_ROOT), "patches": len(PATCH_CACHE_INDEX),
                      "panel_count": len(PANEL), "dapi_included": True}), flush=True)


def cached_arrays(sample, he_file, codex_file):
    key = (sample, he_file, codex_file)
    if key not in PATCH_CACHE_ARRAYS:
        he = np.load(PATCH_CACHE_ROOT / he_file, mmap_mode="r", allow_pickle=False)
        codex = np.load(PATCH_CACHE_ROOT / codex_file, mmap_mode="r", allow_pickle=False)
        if he.ndim != 4 or he.shape[1:] != (3, PATCH, PATCH):
            raise ValueError(f"Unexpected cached HE shape: {he.shape}")
        if codex.ndim != 4 or codex.shape[1:] != (len(PANEL), PATCH, PATCH):
            raise ValueError(f"Unexpected cached CODEX shape: {codex.shape}")
        PATCH_CACHE_ARRAYS[key] = (he, codex)
    return PATCH_CACHE_ARRAYS[key]


def cached_patch(item):
    key = (item["sample"], int(item["x"]), int(item["y"]))
    try:
        offset, he_file, codex_file = PATCH_CACHE_INDEX[key]
    except KeyError as exc:
        raise KeyError(f"Patch missing from local cache: {key}") from exc
    he, codex = cached_arrays(item["sample"], he_file, codex_file)
    return np.asarray(he[offset]), np.asarray(codex[offset])


def compute_full_stats(items, maps, progress_every=250):
    stats = {}
    if PATCH_CACHE_ROOT is not None:
        by_sample = defaultdict(list)
        for row in items:
            by_sample[row["sample"]].append(row)
        for sample in sorted(by_sample):
            rows = by_sample[sample]
            hist = np.zeros((len(PANEL), 65536), dtype=np.uint64)
            offset, he_file, codex_file = PATCH_CACHE_INDEX[(sample, int(rows[0]["x"]), int(rows[0]["y"]))]
            _, codex = cached_arrays(sample, he_file, codex_file)
            for n, row in enumerate(rows, 1):
                offset = PATCH_CACHE_INDEX[(sample, int(row["x"]), int(row["y"]))][0]
                flat = np.asarray(codex[offset], dtype=np.uint16).reshape(len(PANEL), -1)
                for c in range(len(PANEL)):
                    hist[c] += np.bincount(flat[c], minlength=65536).astype(np.uint64)
                if n == 1 or n % progress_every == 0 or n == len(rows):
                    print(json.dumps({"cache_stats_sample": sample, "patches_done": n,
                                      "patches_total": len(rows)}), flush=True)
            cumulative = np.cumsum(hist, axis=1)
            thresholds = np.maximum(1, np.ceil(hist.sum(axis=1) * 0.999).astype(np.uint64))
            q = np.maximum(1, np.argmax(cumulative >= thresholds[:, None], axis=1))
            values = np.arange(65536, dtype=np.float64)[None, :]
            scaled = np.clip(values / q[:, None], 0, 1)
            count = len(rows) * PATCH * PATCH
            sums = (hist * scaled).sum(axis=1, dtype=np.float64)
            sums2 = (hist * np.square(scaled)).sum(axis=1, dtype=np.float64)
            mean01 = sums / count
            var01 = np.maximum(sums2 / count - mean01 ** 2, 1e-6)
            stats[sample] = {"q999_raw_uint16": q.astype(int).tolist(),
                             "q999_raw_uint8": q.astype(int).tolist(),
                             "target_mean": (mean01 * 1.8 - 0.9).tolist(),
                             "target_std": (np.sqrt(var01) * 1.8).tolist(),
                             "pixel_count": int(count), "patch_count": len(rows)}
        return stats
    STATS_CACHE.mkdir(parents=True, exist_ok=True)
    for sample in sorted(maps):
        rows = [x for x in items if x["sample"] == sample]
        source_path = Path(rows[0]["codex_path"])
        source_stat = source_path.stat()
        patches_hash = hashlib.sha256(json.dumps([(int(row["x"]), int(row["y"]), int(row["width"]), int(row["height"])) for row in rows], separators=(",", ":")).encode()).hexdigest()
        signature = {"version": STATS_CACHE_VERSION, "sample": sample, "codex_path": str(source_path), "source_size": source_stat.st_size, "source_mtime_ns": source_stat.st_mtime_ns, "patch_count": len(rows), "patches_hash": patches_hash, "channel_map": maps[sample]}
        cache_path = STATS_CACHE / f"{sample}.json"
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text())
                if all(cached.get(key) == value for key, value in signature.items()):
                    stats[sample] = cached["statistics"]
                    print(json.dumps({"stats_cache_hit": sample}), flush=True)
                    continue
            except (OSError, ValueError, KeyError):
                pass
        arr = open_codex(rows[0]["codex_path"])
        sums = np.zeros(len(PANEL), np.float64); sums2 = np.zeros(len(PANEL), np.float64)
        hist = np.zeros((len(PANEL), 65536), np.int64); count = 0
        for n, row in enumerate(rows, 1):
            y, x = int(row["y"]), int(row["x"])
            crop = np.asarray(arr[:, y:y + PATCH, x:x + PATCH], dtype=np.uint16)
            raw = crop[[maps[sample][m] for m in PANEL]]; flat = raw.reshape(len(PANEL), -1)
            sums += flat.sum(axis=1); sums2 += np.square(flat, dtype=np.float64).sum(axis=1)
            for c in range(len(PANEL)): hist[c] += np.bincount(flat[c], minlength=65536)
            count += flat.shape[1]
            if n == 1 or n % progress_every == 0 or n == len(rows):
                print(json.dumps({"stats_sample": sample, "patches_done": n, "patches_total": len(rows)}), flush=True)
        q = [max(1, int(np.searchsorted(np.cumsum(h) / max(h.sum(), 1), .999))) for h in hist]
        mean = (sums / count).tolist(); var = np.maximum(sums2 / count - np.square(sums / count), 1e-6)
        stats[sample] = {"q999_raw_uint8": q, "target_mean": mean, "target_std": np.sqrt(var).tolist(), "pixel_count": int(count), "patch_count": len(rows)}
        tmp = cache_path.with_suffix(".json.tmp"); tmp.write_text(json.dumps({**signature, "statistics": stats[sample]})); tmp.replace(cache_path)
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
    def __getitem__(self, index):
        item = self.items[index]; sample = item["sample"]
        local_stats = self.stats.get("sample_statistics", self.stats).get(sample)
        if local_stats is None:
            raise KeyError(f"Missing full target statistics for sample {sample}")
        y, x = int(item["y"]), int(item["x"])
        if PATCH_CACHE_ROOT is not None:
            he_cached, raw_cached = cached_patch(item)
            he_scale = 65535.0 if he_cached.dtype.itemsize > 1 else 255.0
            he = np.asarray(he_cached, dtype=np.float32) / he_scale
            raw = np.asarray(raw_cached, dtype=np.float32)
        else:
            he = tifffile.memmap(item["he_path"]); codex = open_codex(item["codex_path"])
            he = np.asarray(he[y:y + PATCH, x:x + PATCH, :3], dtype=np.float32) / 255.0
            raw = np.asarray(codex[[SOURCE_MAPS[sample][m] for m in PANEL], y:y + PATCH, x:x + PATCH], dtype=np.float32)
        q = np.asarray(local_stats["q999_raw_uint8"], np.float32)
        scaled = np.clip(raw / np.maximum(q[:, None, None], 1), 0, 1) * 255.0
        if self.train:
            rng = np.random.default_rng(self.seed + self.epoch * 1000003 + index)
            if PATCH_CACHE_ROOT is not None:
                he = np.clip(he * rng.uniform(.9, 1.1) + rng.uniform(-.04, .04), 0, 1)
                if rng.random() < .5:
                    he = np.ascontiguousarray(he[:, :, ::-1]); scaled = np.ascontiguousarray(scaled[:, :, ::-1])
            else:
                he = np.clip(he * rng.uniform(.9, 1.1) + rng.uniform(-.04, .04), 0, 1)
                if rng.random() < .5: he = np.ascontiguousarray(he[:, ::-1]); scaled = np.ascontiguousarray(scaled[:, :, ::-1])
        visible = self._mask(index); dapi = scaled[0] / 255.0 if visible[0] else np.zeros((PATCH, PATCH), np.float32)
        target = scaled / 255.0 * 1.8 - .9
        supervised = ~visible; supervised[0] = False if visible[0] else supervised[0]
        codex_in = scaled[self.virtues_indices].astype(np.uint8)
        he_chw = he if PATCH_CACHE_ROOT is not None else np.moveaxis(he, -1, 0)
        return {"he": torch.from_numpy(np.concatenate([he_chw, dapi[None]], 0).astype(np.float32)),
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
    corr = (pred_c * target_c).sum(dim=-1) / torch.sqrt(pred_c.square().sum(dim=-1) * target_c.square().sum(dim=-1)).clamp_min(1e-6)
    corr = torch.nan_to_num(corr, nan=0.0).clamp(-1.0, 1.0)
    pcc_loss = ((1.0 - corr) * mask.to(corr.dtype) * weights[None, :]).sum() / (mask.to(corr.dtype) * weights[None, :]).sum().clamp_min(1.)
    return mse + pcc_lambda * pcc_loss, mse

def resolve_virtues(args):
    runner.PANEL = PANEL
    runner.ALIASES.update({"vim": ["vim", "vimentin"], "vimentin": ["vim", "vimentin"],
                           "pdpn": ["pdpn", "podoplanin"], "podoplanin": ["pdpn", "podoplanin"]})
    return ORIGINAL_RESOLVER(args)


def split_by_patch_count(items, seed, val_fraction, test_fraction):
    groups = defaultdict(list)
    for item in items:
        groups[item["sample"]].append(item)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    targets = {"test": round(len(items) * 0.1), "validation": round(len(items) * 0.1)}
    chosen = {"test": [], "validation": []}
    counts = {"test": 0, "validation": 0}
    for split in ("test", "validation"):
        while names and counts[split] < targets[split]:
            name = names.pop(0)
            chosen[split].append(name)
            counts[split] += len(groups[name])
    test_names, val_names = set(chosen["test"]), set(chosen["validation"])
    return ([x for x in items if x["sample"] not in test_names | val_names],
            [x for x in items if x["sample"] in val_names],
            [x for x in items if x["sample"] in test_names])


def load_hnscc_manifest():
    manifest = json.loads(SOURCE_MANIFEST.read_text())
    info = manifest["datasets"]["S-BIAD1638"]
    sample_prefix = os.environ.get("VIPMAE_SAMPLE_PREFIX", "")
    info["patches"] = [row for row in info["patches"]
                       if not sample_prefix or row["sample"].startswith(sample_prefix)]
    metadata = manifest.setdefault("metadata", {})
    cached_stats = OUTPUT_DIR / "train_stats.json" if OUTPUT_DIR else None
    if cached_stats and cached_stats.exists():
        stats = json.loads(cached_stats.read_text())
        expected = {row["sample"] for row in info["patches"]}
        actual = set(stats.get("sample_statistics", {}))
        if stats.get("panel") != PANEL or expected != actual:
            raise RuntimeError("Existing uint16 stats do not match filtered cohort/panel")
        metadata["training_panel"] = PANEL
        metadata["target_statistics_by_sample"] = stats["sample_statistics"]
    else:
        metadata.pop("training_panel", None)
        metadata.pop("target_statistics_by_sample", None)
    if not info["patches"]:
        raise RuntimeError("No HNSCCLNvalidation patches found")
    return manifest


def corrected_full_stats(items, _maps, progress_every=500):
    train_items, _, _ = split_by_patch_count(items, 20261108, 0.1, 0.1)
    train_samples = sorted({row["sample"] for row in train_items})
    hist = np.zeros((len(PANEL), 65536), dtype=np.uint64)
    by_sample = defaultdict(list)
    for row in train_items:
        by_sample[row["sample"]].append(row)
    count = 0
    for sample_index, sample in enumerate(train_samples, 1):
        rows = by_sample[sample]
        arr = open_codex(rows[0]["codex_path"])
        source_indices = [SOURCE_MAPS[sample][marker] for marker in PANEL]
        for channel, source_index in enumerate(source_indices):
            plane = np.asarray(arr[source_index], dtype=np.uint16)
            values = np.concatenate([plane[int(row["y"]):int(row["y"]) + PATCH,
                                           int(row["x"]):int(row["x"]) + PATCH].reshape(-1)
                                     for row in rows])
            hist[channel] += np.bincount(values, minlength=65536).astype(np.uint64)
        count += len(rows) * PATCH * PATCH
        print(json.dumps({"event": "uint16_stats_sample", "sample": sample,
                          "sample_index": sample_index, "samples_total": len(train_samples),
                          "patches_done": count // (PATCH * PATCH),
                          "patches_total": len(train_items)}), flush=True)
    cumulative = np.cumsum(hist, axis=1)
    thresholds = np.maximum(1, np.ceil(hist.sum(axis=1) * 0.999).astype(np.uint64))
    q = np.maximum(1, np.argmax(cumulative >= thresholds[:, None], axis=1))
    raw_values = np.arange(65536, dtype=np.float64)[None, :]
    scaled = np.clip(raw_values / q[:, None], 0, 1)
    sums = (hist * scaled).sum(axis=1, dtype=np.float64)
    sums2 = (hist * np.square(scaled)).sum(axis=1, dtype=np.float64)
    mean01 = sums / max(count, 1)
    var01 = np.maximum(sums2 / max(count, 1) - mean01 ** 2, 1e-6)
    sample_stat = {"q999_raw_uint16": q.astype(int).tolist(),
                   "q999_raw_uint8": q.astype(int).tolist(),
                   "target_mean": (mean01 * 1.8 - 0.9).tolist(),
                   "target_std": (np.sqrt(var01) * 1.8).tolist(),
                   "pixel_count": int(count), "patch_count": len(train_items),
                   "calibration_samples": train_samples}
    print(json.dumps({"event": "uint16_stats_complete", "train_patches": len(train_items),
                      "train_samples": len(train_samples), "dapi_q999_uint16": int(q[0])}), flush=True)
    return {sample: sample_stat for sample in sorted({x["sample"] for x in items})}


def main():
    global OUTPUT_DIR, MANIFEST, load_manifest, split_fixed, compute_full_stats, STATS_CACHE_VERSION
    global ALL_ITEMS, TRAIN_ITEMS, VAL_ITEMS, TEST_ITEMS, STATS, SOURCE_MAPS, ORIGINAL_RESOLVER
    try:
        out_arg = sys.argv[sys.argv.index("--out") + 1]
    except (ValueError, IndexError):
        raise SystemExit("--out is required")
    OUTPUT_DIR = Path(out_arg)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    load_patch_cache()
    MANIFEST = OUTPUT_DIR / "filtered_manifest.json"
    load_manifest = load_hnscc_manifest
    split_fixed = split_by_patch_count
    compute_full_stats = corrected_full_stats
    manifest = load_manifest(); ALL_ITEMS = make_items(manifest); SOURCE_MAPS = sample_maps(ALL_ITEMS)
    print(json.dumps({"skipped_samples": sorted(SKIP_SAMPLES), "remaining_samples": len(SOURCE_MAPS), "remaining_patches": len(ALL_ITEMS)}), flush=True)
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
    if "--epochs" not in sys.argv: sys.argv += ["--epochs", "5", "--patience", "2"]
    runner.main()


if __name__ == "__main__": main()

