from __future__ import annotations

import argparse
import os
import csv
import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader, Dataset

PANEL = [
    "DAPI/Hoechst", "CD45", "CD68", "CD4", "CD8", "CD3", "CD163", "Ki67",
    "SMA", "CD31", "FOXP3", "CD45RO", "CD20", "PD-L1", "PanCK", "CD34",
    "Vimentin", "HLA-DR", "CD11b", "CD11c", "CD56", "CD38", "CD138", "BCL-2",
    "CD45RA", "CD79a", "PAX5", "CD44", "CD117", "CD123", "Podoplanin", "CD71",
    "Na-K-ATPase",
]
CRC_ROOT = Path(os.environ.get("VIPMAE_CRC_ROOT", "data/crc"))
CRC_MANIFEST = Path(os.environ.get("VIPMAE_CRC_MANIFEST", "data/crc/manifest.json"))
BM_ROOT = Path(os.environ.get("VIPMAE_BM_ROOT", "data/bone_marrow"))
BM_SOURCE = Path(os.environ.get("VIPMAE_BM_SOURCE", "data/bone_marrow/source"))
TARGET_MPP = 0.5
PATCH = 224

ALIASES = {
    "dapi/hoechst": ["dapi", "hoechst", "hoechst1", "hoechst 1", "hoechst1n"],
    "cd3": ["cd3", "cd3e"], "cd8": ["cd8", "cd8a"],
    "sma": ["sma", "asma", "alpha-sma", "alphasma"],
    "panck": ["panck", "pan-ck", "pan-cytokeratin", "cytokeratin", "pan cytokeratin"],
    "vimentin": ["vimentin", "vim"], "bcl-2": ["bcl-2", "bcl2"],
    "podoplanin": ["podoplanin", "pdpn"],
    "na-k-atpase": ["na-k-atpase", "nak-atpase", "nakatpase"],
    "ki67": ["ki67", "ki-67"], "foxp3": ["foxp3", "foxp3"],
    "cd79a": ["cd79a", "cd79a"], "cd11b": ["cd11b"], "cd11c": ["cd11c"],
    "pd-l1": ["pd-l1", "pdl1"], "hla-dr": ["hla-dr", "hladr"],
    "cd117": ["cd117", "cd117 (c-kit)", "c-kit"],
}


def norm(value: str) -> str:
    value = value.split(" - ", 1)[0].split(" – ", 1)[0].strip().casefold()
    return re.sub(r"[^a-z0-9]+", "", value)


def aliases(marker: str) -> set[str]:
    values = [marker, *ALIASES.get(marker.casefold(), [])]
    return {norm(x) for x in values}


def read_panel(path: Path, drop_nonmarkers=False) -> list[str]:
    result = []
    for raw in path.read_text(errors="replace").splitlines():
        text = raw.strip()
        if not text:
            continue
        if drop_nonmarkers and norm(text).startswith(("blank", "empty", "draq5", "hande")):
            continue
        result.append(text)
    return result


def resolve(marker: str, names: list[str], dataset: str) -> int | None:
    wanted = aliases(marker)
    canonical = [i for i, name in enumerate(names) if norm(name) == norm(marker)]
    if len(canonical) == 1:
        return canonical[0]
    if len(canonical) > 1:
        raise ValueError(f"ambiguous canonical {dataset} mapping for {marker}: {[names[i] for i in canonical]}")
    hits = [i for i, name in enumerate(names)
            if norm(name) in wanted or norm(marker) in aliases(name)]
    if len(hits) > 1:
        raise ValueError(f"ambiguous {dataset} mapping for {marker}: {[names[i] for i in hits]}")
    return hits[0] if hits else None


def load_maps(crc_root=CRC_ROOT, bm_source=BM_SOURCE):
    maps = {}
    for subset_dir in sorted(Path(crc_root).glob("*_hyperstacks")):
        subset = subset_dir.name.removesuffix("_hyperstacks")
        labels = read_panel(subset_dir / "channelNames.txt")
        if not labels or norm(labels[0]) not in aliases(PANEL[0]):
            first = labels[0] if labels else "<empty panel>"
            raise ValueError(f"expected CRC nuclear marker at plane 0 for {subset}, found {first!r}")
        maps[subset] = {m: (0 if m == PANEL[0] else resolve(m, labels, subset)) for m in PANEL}
        # Hoechst plane 0 is the nuclear channel; protein plane indices remain their TIFF indices.
        maps[subset][PANEL[0]] = 0
    group_dirs = json.loads(os.environ.get("VIPMAE_BM_GROUP_DIRS", '{"group_a":"group_a","group_b":"group_b"}'))
    for group, folder in group_dirs.items():
        labels = read_panel(Path(bm_source) / folder / "MarkerList.txt")
        if not labels or norm(labels[0]) not in aliases(PANEL[0]):
            first = labels[0] if labels else "<empty panel>"
            raise ValueError(f"expected Bone Marrow DAPI at channel 0 for {group}, found {first!r}")
        maps[group] = {m: (0 if m == PANEL[0] else resolve(m, labels, group)) for m in PANEL}
    return maps


def mapping_report(maps, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset_subset", "target_index", "target_marker", "source_channel_index", "available"])
        for subset, mapping in maps.items():
            for i, marker in enumerate(PANEL):
                idx = mapping[marker]
                w.writerow([subset, i, marker, "" if idx is None else idx, idx is not None])
    missing_everywhere = [m for m in PANEL if not any(x[m] is not None for x in maps.values())]
    if missing_everywhere:
        raise ValueError(f"targets unavailable in all panels: {missing_everywhere}")


def resolve_virtues_markers(args):
    sys.path.insert(0, args.vipmae_repo)
    sys.path.insert(0, args.virtues_root)
    from extract_virtues_features import read_map
    from virtues.utils.utils import load_marker_embedding_dict
    marker_map = read_map(args.marker_map)
    embedding_dict = load_marker_embedding_dict(args.marker_embeddings)
    pairs = []
    for i, marker in enumerate(PANEL):
        if i == 0:
            continue
        candidates = [name for name in marker_map if marker_map[name] in embedding_dict]
        exact = [name for name in candidates if norm(name) == norm(marker)]
        if len(exact) > 1:
            raise ValueError(f"duplicate canonical VirTues mapping for {marker}: {exact}")
        if exact:
            pairs.append((i, exact[0]))
            continue
        fallback = [name for name in candidates if norm(name) in aliases(marker)]
        if fallback:
            pairs.append((i, fallback[0]))
    return pairs


def crop_resize(image, x, y, width, height, out_size=PATCH, interpolation=cv2.INTER_LINEAR):
    tile = np.asarray(image[y:y + height, x:x + width])
    if tile.shape[0] != height or tile.shape[1] != width:
        raise ValueError(f"crop outside image: x={x} y={y} w={width} h={height}, image={image.shape}")
    if tile.ndim == 2:
        return cv2.resize(tile, (out_size, out_size), interpolation=interpolation)
    return cv2.resize(tile, (out_size, out_size), interpolation=interpolation)


@lru_cache(maxsize=16)
def tiff_memmap(path: str):
    return tifffile.memmap(path)


@lru_cache(maxsize=8)
def tiff_read(path: str):
    return tifffile.imread(path)


def crc_planes(path: str):
    arr = tiff_memmap(path)
    # Tiff series are TCYX for this dataset; expose flattened channel/page order.
    if arr.ndim == 4:
        return arr.reshape((-1, arr.shape[-2], arr.shape[-1]))
    if arr.ndim == 3:
        return arr
    raise ValueError(f"unsupported CODEX shape {arr.shape}: {path}")


def crc_he(path: str):
    arr = tiff_read(path)
    if arr.ndim == 4:
        arr = arr[0]
    return arr


@lru_cache(maxsize=128)
def load_bm_mpp(sample: str, bm_source: str = str(BM_SOURCE)) -> float:
    source = Path(bm_source)
    candidates = list(source.rglob(f"{sample}*.qptiff"))
    if not candidates:
        raise FileNotFoundError(f"cannot locate source QPTIFF for Bone Marrow sample {sample}; MPP must be verified")
    with tifffile.TiffFile(candidates[0]) as tf:
        page = tf.pages[0]
        xr = page.tags.get("XResolution")
        unit = page.tags.get("ResolutionUnit")
        if xr is None or unit is None:
            raise ValueError(f"QPTIFF lacks XResolution/ResolutionUnit metadata: {candidates[0]}")
        num, den = xr.value
        pixels_per_unit = num / den
        unit_value = int(unit.value)
        if unit_value == 3:  # centimeter
            return 10000.0 / pixels_per_unit
        if unit_value == 2:  # inch
            return 25400.0 / pixels_per_unit
        raise ValueError(f"unsupported QPTIFF ResolutionUnit={unit_value}: {candidates[0]}")


def build_crc_items(manifest):
    items = []
    for subset, info in manifest["subsets"].items():
        for entry in info["patches"]:
            items.append({"kind": "crc", "subset": subset, **entry})
    return items


def build_bm_items(manifest):
    items = []
    for sample, meta in manifest.items():
        group = meta.get("group", "Normal")
        for entry in meta["patches"]:
            items.append({"kind": "bm", "sample": sample, "subset": group, **entry})
    return items


def split_by_sample(items, seed, val_fraction=.1, test_fraction=.1):
    groups = defaultdict(list)
    for item in items:
        key = item["sample"] if item["kind"] == "crc" else item["sample"]
        groups[(item["kind"], item["subset"], key)].append(item)
    train, val, test = [], [], []
    rng = random.Random(seed)
    by_source = defaultdict(list)
    for key in groups:
        by_source[key[:2]].append(key)
    for source, sample_keys in by_source.items():
        rng.shuffle(sample_keys)
        if len(sample_keys) >= 3:
            nv = max(1, int(round(len(sample_keys) * val_fraction)))
            nt = max(1, int(round(len(sample_keys) * test_fraction)))
            if nv + nt >= len(sample_keys):
                nv = nt = 1
            val_keys = set(sample_keys[:nv]); test_keys = set(sample_keys[nv:nv + nt])
        elif len(sample_keys) == 2:
            val_keys, test_keys = {sample_keys[0]}, {sample_keys[1]}
        else:
            val_keys, test_keys = set(), set()
        for key in sample_keys:
            if key in val_keys:
                val.extend(groups[key])
            elif key in test_keys:
                test.extend(groups[key])
            else:
                train.extend(groups[key])
    if not val or not test or not train:
        raise ValueError("sample split produced an empty train/validation/test set")
    return train, val, test


class MultiPatchDataset(Dataset):
    def __init__(self, items, bm_manifest, maps, stats, virtues_indices, train, seed,
                 bm_root=BM_ROOT, bm_source=BM_SOURCE):
        self.items, self.bm_manifest, self.maps = items, bm_manifest, maps
        self.bm_root, self.bm_source = Path(bm_root), Path(bm_source)
        self.stats, self.virtues_indices = stats, virtues_indices
        self.target_mean = {
            subset: np.asarray(values, np.float32)
            for subset, values in stats.get("target_mean_by_subset", {}).items()
        }
        self.target_std = {
            subset: np.asarray(values, np.float32)
            for subset, values in stats.get("target_std_by_subset", {}).items()
        }
        self.train, self.seed, self.epoch = train, seed, 0
        self.eval_task = "he_dapi"
        self.bm_arrays = {}
        for item in items:
            if item["kind"] == "bm" and item["sample"] not in self.bm_arrays:
                sample = item["sample"]
                entry = bm_manifest[sample]["patches"][0]
                root = self.bm_root / sample
                self.bm_arrays[sample] = (np.load(root / entry["he_array"], mmap_mode="r"),
                                          np.load(root / entry["codex_array"], mmap_mode="r"))
        self.available = {subset: np.array([maps[subset][m] is not None for m in PANEL], dtype=bool)
                          for subset in maps}

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.items)

    def _mask(self, index, available):
        rng = np.random.default_rng(self.seed + self.epoch * 1000003 + index * 7919)
        visible = np.zeros(len(PANEL), dtype=bool)
        eligible = np.flatnonzero(available & np.array([i in self.virtues_indices for i in range(len(PANEL))]))
        eligible = eligible[eligible > 0]
        if self.train:
            count = int(rng.choice([0, 4, 8, 12]))
            if count == 0:
                visible[0] = available[0]
                return visible, count
            if len(eligible) < count:
                raise ValueError(f"need {count} visible markers, only have {len(eligible)} mapped/available")
            visible[rng.choice(eligible, size=count, replace=False)] = True
            return visible, count
        if self.eval_task == "he_dapi":
            visible[0] = available[0]
            return visible, 0
        count = int(self.eval_task.removeprefix("fixed"))
        eligible = np.flatnonzero(available & np.array([i in self.virtues_indices for i in range(len(PANEL))]))
        eligible = eligible[eligible > 0]
        if len(eligible) < count:
            raise ValueError(f"validation needs {count} visible markers, only {len(eligible)} are mapped/available")
        visible[eligible[:count]] = True
        return visible, count

    def _read(self, item):
        mapping = self.maps[item["subset"]]
        available = np.array([mapping[m] is not None for m in PANEL], dtype=bool)
        if item["kind"] == "bm":
            hearr, codexarr = self.bm_arrays[item["sample"]]
            off = int(item["offset"])
            he = np.asarray(hearr[off])
            if he.shape[-1] != 3 and he.shape[0] == 3:
                he = np.moveaxis(he, 0, -1)
            codex = np.asarray(codexarr[off])
            mpp = load_bm_mpp(item["sample"], str(self.bm_source))
            source_window = min(PATCH, max(1, int(round(PATCH * TARGET_MPP / mpp))))
            a = (PATCH - source_window) // 2
            he = crop_resize(he, a, a, source_window, source_window, interpolation=cv2.INTER_LINEAR)
            src_indices = [mapping[m] for m in PANEL]
            valid_indices = [src for src in src_indices if src is not None]
            out = np.zeros((len(PANEL), PATCH, PATCH), dtype=np.uint16)
            if valid_indices:
                selected = np.asarray(codex[valid_indices, a:a + source_window, a:a + source_window])
                resized = cv2.resize(np.moveaxis(selected, 0, -1), (PATCH, PATCH), interpolation=cv2.INTER_LINEAR)
                if resized.ndim == 2:
                    resized = resized[..., None]
                out[np.flatnonzero(available)] = np.moveaxis(resized, -1, 0).astype(np.uint16, copy=False)
            return he, out, available, {"sample": item["sample"], "x": item["x"], "y": item["y"]}
        he = crc_he(item["he_path"])
        planes = crc_planes(item["codex_path"])
        x, y = int(item["source_x"]), int(item["source_y"])
        width, height = int(item["source_width"]), int(item["source_height"])
        he_tile = crop_resize(he, x, y, width, height, interpolation=cv2.INTER_LINEAR)
        src_indices = [mapping[m] for m in PANEL]
        valid_indices = [src for src in src_indices if src is not None]
        out = np.zeros((len(PANEL), PATCH, PATCH), dtype=np.uint16)
        if valid_indices:
            selected = np.asarray(planes[valid_indices, y:y + height, x:x + width])
            resized = cv2.resize(np.moveaxis(selected, 0, -1), (PATCH, PATCH), interpolation=cv2.INTER_LINEAR)
            if resized.ndim == 2:
                resized = resized[..., None]
            out[np.flatnonzero(available)] = np.moveaxis(resized, -1, 0).astype(np.uint16, copy=False)
        return he_tile, out, available, {"sample": item["sample"], "x": item["x"], "y": item["y"]}

    def __getitem__(self, index):
        item = self.items[index]
        he, raw, available, coords = self._read(item)
        if he.ndim != 3 or he.shape[-1] != 3:
            raise ValueError(f"expected RGB H&E tile, got {he.shape} for {coords}")
        scaled = np.zeros_like(raw, dtype=np.uint8)
        for i, marker in enumerate(PANEL):
            if available[i]:
                q = self.stats["q999_by_subset"][item["subset"]][i]
                scaled[i] = np.clip(raw[i].astype(np.float32) * (255.0 / max(float(q), 1)), 0, 255).astype(np.uint8)
        he = he.astype(np.float32) / 255.0
        if self.train:
            rng = np.random.default_rng(self.seed + self.epoch * 1000003 + index)
            he = np.clip(he * rng.uniform(.9, 1.1) + rng.uniform(-.04, .04), 0, 1)
            if rng.random() < .5:
                he = np.ascontiguousarray(he[:, ::-1])
                scaled = np.ascontiguousarray(scaled[:, :, ::-1])
        visible, mode = self._mask(index, available)
        dapi = scaled[0].astype(np.float32) / 255.0 if mode == 0 else np.zeros((PATCH, PATCH), np.float32)
        he4 = np.concatenate([np.moveaxis(he, -1, 0), dapi[None]], axis=0)
        target_raw = scaled.astype(np.float32) / 255.0 * 1.8 - .9
        subset = item["subset"]
        target = (target_raw - self.target_mean[subset][:, None, None]) / self.target_std[subset][:, None, None]
        supervised = available & ~visible
        if mode == 0:
            supervised[0] = False
        codex_in = scaled[self.virtues_indices]
        vis_in = visible[self.virtues_indices]
        # `scaled` is already mapped so that each channel's train-split q99.9 is 255.
        q_in = np.full(len(self.virtues_indices), 255.0, dtype=np.float32)
        # online_sp_features expects byte-valued input and the per-channel clipping vector.
        return {"he": torch.from_numpy(he4.astype(np.float32)),
                "codex": torch.from_numpy(codex_in.copy()), "visible": torch.from_numpy(visible),
                "visible_virtues": torch.from_numpy(vis_in), "q999_virtues": torch.from_numpy(q_in),
                "target": torch.from_numpy(target.astype(np.float32)), "supervised": torch.from_numpy(supervised),
                "sample": coords["sample"], "subset": item["subset"], "x": coords["x"], "y": coords["y"]}


def estimate_stats(items, bm_manifest, maps, out_path, seed, bm_root=BM_ROOT, bm_source=BM_SOURCE, sample_cap=250, q999_override=None):
    # Quantiles are sampled; raw and normalized moments cover every subset patch.
    rng = random.Random(seed)
    by_subset = defaultdict(list)
    for item in items:
        by_subset[item["subset"]].append(item)
    q_by_subset = q999_override
    if q_by_subset is None:
        q_by_subset = {}
        for subset, rows in by_subset.items():
            rng.shuffle(rows)
            rows = rows[:sample_cap]
            hist = np.zeros((len(PANEL), 65536), dtype=np.uint64)
            ds = MultiPatchDataset(rows, bm_manifest, maps,
                                   {"q999_by_subset": {subset: [65535] * len(PANEL), "Normal": [255]*len(PANEL), "AML_NSM": [255]*len(PANEL)}},
                                   [], False, seed, bm_root=bm_root, bm_source=bm_source)
            for j in range(len(ds)):
                _, raw, available, _ = ds._read(rows[j])
                for ch in np.flatnonzero(available):
                    vals = raw[ch, ::8, ::8].astype(np.uint16)
                    hist[ch] += np.bincount(vals.ravel(), minlength=65536).astype(np.uint64)
            qs = []
            for ch in range(len(PANEL)):
                if hist[ch].sum() == 0:
                    qs.append(1)
                else:
                    qs.append(max(1, int(np.searchsorted(np.cumsum(hist[ch]), hist[ch].sum() * .999))))
            q_by_subset[subset] = qs
    else:
        missing = set(by_subset) - set(q_by_subset)
        if missing:
            raise ValueError(f"reused q99.9 calibration lacks subsets: {sorted(missing)}")
        q_by_subset = {subset: q_by_subset[subset] for subset in by_subset}
    raw_means_by_subset, means_by_subset, stds_by_subset, counts_by_subset = {}, {}, {}, {}
    for subset, rows in by_subset.items():
        sums = np.zeros(len(PANEL), np.float64)
        raw_sums = np.zeros(len(PANEL), np.float64)
        sums2 = np.zeros(len(PANEL), np.float64)
        counts = np.zeros(len(PANEL), np.int64)
        temp = MultiPatchDataset(rows, bm_manifest, maps,
                                 {"q999_by_subset": q_by_subset}, [], False, seed,
                                 bm_root=bm_root, bm_source=bm_source)
        for row_index, item in enumerate(rows, 1):
            _, raw, available, _ = temp._read(item)
            for ch in np.flatnonzero(available):
                raw_values = raw[ch].astype(np.float32)
                z = np.clip(raw_values / max(q_by_subset[subset][ch], 1), 0, 1) * 1.8 - .9
                sums[ch] += z.sum(dtype=np.float64)
                sums2[ch] += np.square(z, dtype=np.float64).sum()
                raw_sums[ch] += raw_values.sum(dtype=np.float64)
                counts[ch] += raw_values.size
            if row_index % 100 == 0 or row_index == len(rows):
                print(json.dumps({"stats_progress": True, "subset": subset,
                                  "patches_done": row_index, "patches_total": len(rows)}), flush=True)
        mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        var = np.maximum(np.divide(sums2, counts, out=np.ones_like(sums2), where=counts > 0) - mean ** 2, 1e-4)
        raw_means_by_subset[subset] = np.divide(raw_sums, counts, out=np.zeros_like(raw_sums), where=counts > 0).tolist()
        means_by_subset[subset] = mean.tolist()
        stds_by_subset[subset] = np.sqrt(var).tolist()
        counts_by_subset[subset] = counts.tolist()
    stats = {"panel": PANEL, "target_mpp": TARGET_MPP, "q999_by_subset": q_by_subset,
             "raw_mean_intensity_by_subset": raw_means_by_subset,
             "target_mean_by_subset": means_by_subset, "target_std_by_subset": stds_by_subset,
             "moment_pixel_count_by_subset": counts_by_subset,
             "calibration": "q99.9 estimated from deterministic sampled patches (8-pixel grid, max 250/subset); raw mean and normalized mean/std accumulated over every pixel of every patch in each complete dataset subset"}
    Path(out_path).write_text(json.dumps(stats, indent=2))
    return stats


def items_fingerprint(items):
    keys = []
    for item in items:
        if item["kind"] == "crc":
            keys.append((item["kind"], item["subset"], item["sample"], int(item["x"]), int(item["y"])))
        else:
            keys.append((item["kind"], item["subset"], item["sample"], int(item["offset"])))
    payload = json.dumps(sorted(keys), separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


@torch.no_grad()
def online_sp_features_batch(virtues, channel_ids, codex, visible, q999_batch, device):
    """VirTues feature extraction with per-sample q99.9 vectors for mixed subsets."""
    xs, masks = [], []
    for sample, visible_one, q999_one in zip(codex, visible.bool(), q999_batch):
        raw = sample.to(device, non_blocking=True).float()
        q = q999_one.to(device=device, dtype=torch.float32)
        x = torch.log1p(torch.minimum(raw, q[:, None, None]) / q[:, None, None]) / np.log(2.0)
        xs.append(x * visible_one[:, None, None].to(x.dtype))
        masks.append((~visible_one)[:, None, None].expand(visible_one.shape[0], 28, 28))
    with torch.autocast(device_type="cuda", enabled=device.type == "cuda", dtype=torch.float16):
        result = virtues.forward(xs, [channel_ids] * len(xs), masks)
    features = []
    for feature in result.patch_summary:
        while feature.ndim > 3:
            feature = feature.mean(dim=0)
        if tuple(feature.shape) != (28, 28, 512):
            raise ValueError(f"VirTues output must be (28,28,512), got {tuple(feature.shape)}")
        features.append(feature.float())
    return torch.stack(features)


def main():
    ap = argparse.ArgumentParser(description="Train v17 on Bone Marrow + CRC_FFPE at 0.5 um/px")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bm-root", default=str(BM_ROOT))
    ap.add_argument("--crc-manifest", default=str(CRC_MANIFEST))
    ap.add_argument("--crc-root", default=str(CRC_ROOT))
    ap.add_argument("--bm-source", default=str(BM_SOURCE))
    ap.add_argument("--init-checkpoint", default=None, help="optional pretrained checkpoint for weight initialization")
    ap.add_argument("--resume", default=None,
                    help="resume a training checkpoint, including optimizer and epoch state")
    ap.add_argument("--epochs", type=int, default=24); ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--patches", type=int, default=None,
                    help="maximum training patches; default uses every patch in the training split")
    ap.add_argument("--seed", type=int, default=20261102); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--log-every-steps", type=int, default=100)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--bone-marrow-h-only", action="store_true", help="use only Bone Marrow samples whose sample name starts with H")
    ap.add_argument("--train-all-patches", action="store_true", help="train on every selected manifest patch without held-out splits")
    ap.add_argument("--q999-from", default=None, help="reuse per-subset q99.9 calibration from an existing stats JSON")
    ap.add_argument("--virtues-root", default=os.environ.get("VIRTUES_ROOT"))
    ap.add_argument("--virtues-config", default=os.environ.get("VIRTUES_CONFIG"))
    ap.add_argument("--virtues-weights", default=os.environ.get("VIRTUES_WEIGHTS"))
    ap.add_argument("--marker-map", default=os.environ.get("VIRTUES_MARKER_MAP"))
    ap.add_argument("--marker-embeddings", default=os.environ.get("VIRTUES_MARKER_EMBEDDINGS"))
    ap.add_argument("--virtues-cache", default=os.environ.get("VIPMAE_VIRTUES_CACHE", ".cache/vipmae/virtues"))
    ap.add_argument("--uni2h-checkpoint", default=os.environ.get("UNI2H_CHECKPOINT"))
    ap.add_argument("--vipmae-repo", default=os.environ.get("VIPMAE_EXTERNAL_REPO"))
    ap.add_argument("--lora-rank", type=int, default=0)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--he-backbone", choices=["uni2h","hoptimus0"], default="uni2h")
    ap.add_argument("--hoptimus-checkpoint", default=os.environ.get("HOPTIMUS0_CHECKPOINT"))
    ap.add_argument("--reference-split", default=None)
    ap.add_argument("--startup-check-steps", type=int, default=0)
    args = ap.parse_args()
    if args.resume and args.init_checkpoint:
        ap.error("--resume and --init-checkpoint cannot be used together")
    if args.patches is not None and args.patches <= 0:
        ap.error("--patches must be a positive integer")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    maps = load_maps(args.crc_root, args.bm_source); mapping_report(maps, out / "marker_channel_mapping.csv")
    crc_meta = json.loads(Path(args.crc_manifest).read_text())
    if abs(float(crc_meta["metadata"]["target_pixel_size_um"]) - TARGET_MPP) > 1e-6:
        raise ValueError("CRC manifest is not at 0.5 um/px")
    bm_manifest = json.loads((Path(args.bm_root) / "manifest.json").read_text())
    crc_items = build_crc_items(crc_meta); bm_items = build_bm_items(bm_manifest)
    if args.bone_marrow_h_only:
        bm_items = [item for item in bm_items if item["sample"].startswith("H")]
        if not bm_items:
            raise ValueError("--bone-marrow-h-only selected no Bone Marrow patches")
    all_items = crc_items + bm_items
    if args.train_all_patches:
        train_items, val_items, test_items = list(all_items), [], []
    else:
        train_items, val_items, test_items = split_by_sample(all_items, args.seed, args.val_fraction, args.test_fraction)
    mapping_report(maps, out / "marker_channel_mapping.csv")
    virtues_pairs = resolve_virtues_markers(args)
    virtues_indices = [i for i, _ in virtues_pairs]
    if len(virtues_indices) < 12:
        raise ValueError(f"VirTues supports only {len(virtues_indices)} requested proteins; HE+12 mode cannot run")
    unsupported_subsets = {
        subset: [PANEL[i] for i in range(1, len(PANEL))
                 if maps[subset][PANEL[i]] is not None and i not in virtues_indices]
        for subset in maps
    }
    too_small = {subset: sum(maps[subset][PANEL[i]] is not None and i in virtues_indices
                              for i in range(1, len(PANEL)))
                 for subset in maps}
    too_small = {subset: n for subset, n in too_small.items() if n < 12}
    if too_small:
        raise ValueError(f"HE+12 visible mode is impossible in subsets: {too_small}")
    if args.preflight_only:
        # Read one physical record from every source subset to validate TIFF shape and mapped indices.
        probes = {}
        mask_checks = {}
        probed_crc_files = set()
        bm_mpp_by_sample = {}
        for item in bm_items:
            sample = item["sample"]
            if sample not in bm_mpp_by_sample:
                bm_mpp_by_sample[sample] = load_bm_mpp(sample, args.bm_source)
        preflight_stats = {"q999_by_subset": {subset: [255] * len(PANEL) for subset in maps},
                           "target_mean_by_subset": {subset: np.zeros(len(PANEL)) for subset in maps},
                           "target_std_by_subset": {subset: np.ones(len(PANEL)) for subset in maps}}
        for item in all_items:
            if item["subset"] in probes:
                continue
            probe = MultiPatchDataset([item], bm_manifest, maps,
                                      preflight_stats, virtues_indices, False, args.seed,
                                      bm_root=args.bm_root, bm_source=args.bm_source)
            he, raw, avail, coords = probe._read(item)
            if item["kind"] == "crc" and item["codex_path"] not in probed_crc_files:
                planes = crc_planes(item["codex_path"])
                labels = read_panel(Path(args.crc_root) / f"{item['subset']}_hyperstacks" / "channelNames.txt")
                extra_names = labels[planes.shape[0]:]
                if len(labels) < planes.shape[0] or any(not norm(name).startswith("handech") for name in extra_names):
                    raise ValueError(f"channel-name entries {len(labels)} do not align with {planes.shape[0]} TIFF planes; unexpected trailing names={extra_names}")
                invalid = {marker: idx for marker, idx in maps[item["subset"]].items()
                           if idx is not None and idx >= planes.shape[0]}
                if invalid:
                    raise ValueError(f"mapped target indices exceed TIFF plane count for {item['subset']}: {invalid}")
                probed_crc_files.add(item["codex_path"])
            task_checks = {}
            for task, count in (("he_dapi", 0), ("fixed4", 4), ("fixed8", 8), ("fixed12", 12)):
                probe.eval_task = task
                example = probe[0]
                visible = example["visible"].numpy()
                supervised = example["supervised"].numpy()
                if np.any(supervised & ~avail) or np.any(supervised & visible):
                    raise AssertionError(f"invalid supervised mask for {item['subset']} {task}")
                if task == "he_dapi" and (visible[0] != avail[0] or supervised[0]):
                    raise AssertionError(f"HE+DAPI rule failed for {item['subset']}")
                if task != "he_dapi" and int(visible.sum()) != count:
                    raise AssertionError(f"visible count mismatch for {item['subset']} {task}: {visible.sum()}")
                if example["he"].shape != (4, PATCH, PATCH) or example["target"].shape != (len(PANEL), PATCH, PATCH):
                    raise AssertionError(f"dataset tensor shape mismatch for {item['subset']} {task}")
                task_checks[task] = {"visible": int(visible.sum()), "supervised": int(supervised.sum()),
                                     "unavailable_supervised": int(np.sum(supervised & ~avail))}
            mask_checks[item["subset"]] = task_checks
            probes[item["subset"]] = {"he_shape": list(he.shape), "raw_shape": list(raw.shape),
                                       "available": int(avail.sum()), "example": coords,
                                       "channel_names_count": len(read_panel(Path(args.crc_root) / f"{item['subset']}_hyperstacks" / "channelNames.txt")) if item["kind"] == "crc" else None}
        # Verify that unavailable and visible outputs receive no loss gradient.
        from vipmae_final.training.objectives import loss
        loss_mask_check = {}
        for subset, mapping in maps.items():
            available = torch.tensor([mapping[m] is not None for m in PANEL], dtype=torch.bool)
            eligible = [i for i in range(1, len(PANEL)) if available[i] and i in virtues_indices]
            for task, count in (("he_dapi", 0), ("fixed4", 4), ("fixed8", 8), ("fixed12", 12)):
                visible = torch.zeros(len(PANEL), dtype=torch.bool)
                if task == "he_dapi":
                    visible[0] = available[0]
                else:
                    visible[eligible[:count]] = True
                supervised = available & ~visible
                if task == "he_dapi":
                    supervised[0] = False
                pred = torch.zeros((1, len(PANEL), 4, 4), requires_grad=True)
                target = torch.ones_like(pred)
                objective, _ = loss(pred, target, supervised[None], torch.ones(len(PANEL)))
                objective.backward()
                grad = pred.grad[0].abs().sum(dim=(1, 2))
                if torch.any(grad[~supervised] != 0) or torch.any(grad[supervised] <= 0):
                    raise AssertionError(f"loss mask gradient check failed for {subset} {task}")
                loss_mask_check[f"{subset}:{task}"] = "passed"
        print(json.dumps({"panel": PANEL, "bone_marrow_patches": len(bm_items), "crc_patches": len(crc_items),
                          "crc_subsets": {k: v["patch_count"] for k, v in crc_meta["subsets"].items()},
                          "train": len(train_items), "validation": len(val_items), "test": len(test_items),
                          "mapping_csv": str(out / "marker_channel_mapping.csv"),
                          "virtues_markers": [name for _, name in virtues_pairs],
                          "unsupported_virtues_by_subset": unsupported_subsets,
                          "probes": probes,
                          "sampling_mask_checks": mask_checks,
                          "loss_gradient_checks": loss_mask_check,
                          "bone_marrow_mpp_by_sample": bm_mpp_by_sample,
                          "crc_mpp": crc_meta["metadata"]["source_pixel_size_um"], "target_mpp": TARGET_MPP}, indent=2))
        return
    if not args.train_all_patches and args.patches is not None:
        # Keep dataset representation balanced by source, while respecting --patches.
        pools = defaultdict(list)
        for item in train_items:
            pools[(item["kind"], item["subset"])].append(item)
        rng = random.Random(args.seed)
        for values in pools.values(): rng.shuffle(values)
        n_each = args.patches // len(pools)
        selected = []
        for values in pools.values(): selected.extend(values[:n_each])
        if len(selected) < args.patches:
            rest = [x for values in pools.values() for x in values[n_each:]]
            rng.shuffle(rest); selected.extend(rest[:args.patches - len(selected)])
        train_items = selected
    stats_path = out / "train_stats.json"
    train_fingerprint = items_fingerprint(train_items)
    stats_fingerprint = items_fingerprint(all_items)
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        if stats.get("all_items_sha256") != stats_fingerprint:
            raise ValueError("train_stats.json was calibrated on a different full-subset manifest; choose a new --out")
    else:
        q999_override = json.loads(Path(args.q999_from).read_text())["q999_by_subset"] if args.q999_from else None
        stats = estimate_stats(all_items, bm_manifest, maps, stats_path, args.seed,
                               bm_root=args.bm_root, bm_source=args.bm_source, q999_override=q999_override)
        stats["q999_source"] = args.q999_from or "sampled from full manifest"
        stats["all_items_sha256"] = stats_fingerprint
        stats["train_items_sha256"] = train_fingerprint
        stats_path.write_text(json.dumps(stats, indent=2))
    from vipmae_final.features.foundation_models import load_virtues
    from vipmae_final.models.histology_proteomics import HistologyProteomicsModel
    from vipmae_final.training.objectives import loss, safe_pcc
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    # VirTues can encode only markers with registered embeddings; unavailable embeddings are never exposed as visible input.
    from virtues.utils.utils import load_marker_embedding_dict
    embedding_dict = load_marker_embedding_dict(args.marker_embeddings)
    virtues_names = [key for _, key in virtues_pairs]
    virtues, channel_ids_small = load_virtues(args, device, virtues_names)
    from vipmae_final.features.he_encoders import load_he_encoder, extract_he_features
    he_model, _ = load_he_encoder(args, device)
    he_metadata = he_model._vipmae_he_metadata
    (out / "he_encoder.json").write_text(json.dumps(he_metadata, indent=2))
    train_ds = MultiPatchDataset(train_items, bm_manifest, maps, stats, virtues_indices, True, args.seed,
                                 bm_root=args.bm_root, bm_source=args.bm_source)
    val_ds = MultiPatchDataset(val_items, bm_manifest, maps, stats, virtues_indices, False, args.seed,
                               bm_root=args.bm_root, bm_source=args.bm_source)
    test_ds = MultiPatchDataset(test_items, bm_manifest, maps, stats, virtues_indices, False, args.seed,
                                bm_root=args.bm_root, bm_source=args.bm_source)
    model = HistologyProteomicsModel(len(PANEL), 256, 6, 8, he_feature_dim=1536, sp_feature_dim=512).to(device)
    if args.init_checkpoint:
        init = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        # Transfer matching backbone/decoder weights and compatible marker-specific heads.
        # Migrate matching decoder trunk weights; channel-specific output heads remain initialized for the new panel.
        current = model.state_dict(); old = init["model"]
        old_names = init.get("config", {}).get("marker_names", [])
        if not old_names:
            raise ValueError("initial checkpoint has no config.marker_names; cannot safely migrate marker-specific weights")
        old_indices = {i: resolve(target, old_names, "v16 checkpoint") for i, target in enumerate(PANEL)}
        new_index_for_old = {old_i: new_i for new_i, old_i in old_indices.items() if old_i is not None}
        with torch.no_grad():
            for key, value in old.items():
                if key.startswith("marker_head."):
                    match = re.match(r"marker_head\.(\d+)\.(.*)", key)
                    if match:
                        old_i, tail = int(match.group(1)), match.group(2)
                        if 0 <= old_i < len(old_names):
                            new_i = new_index_for_old.get(old_i)
                            target_key = f"marker_head.{new_i}.{tail}" if new_i is not None else None
                            if target_key in current and current[target_key].shape == value.shape:
                                current[target_key].copy_(value)
                elif key == "biomarker_queries" and value.ndim == current[key].ndim:
                    for new_i, old_i in old_indices.items():
                        if old_i is not None and new_i < current[key].shape[1] and old_i < value.shape[1]:
                            current[key][:, new_i].copy_(value[:, old_i])
                elif key == "mask_proj.weight" and value.ndim == current[key].ndim:
                    for new_i, old_i in old_indices.items():
                        if old_i is not None and new_i < current[key].shape[1] and old_i < value.shape[1]:
                            current[key][:, new_i].copy_(value[:, old_i])
                elif key in current and value.shape == current[key].shape:
                    current[key].copy_(value)
                elif key == "biomarker_queries" and value.shape[1] == current[key].shape[1]:
                    current[key].copy_(value)
        model.load_state_dict(current)
    
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(os.environ.get("VIPMAE_LR", "1e-4")), weight_decay=float(os.environ.get("VIPMAE_WEIGHT_DECAY", ".05")))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    amp_name = os.environ.get("VIPMAE_AMP_DTYPE", "float16").lower()
    amp_dtype = torch.bfloat16 if amp_name in ("bf16", "bfloat16") else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and amp_dtype == torch.float16)
    weights = torch.ones(len(PANEL), device=device)
    loaders = {"train": DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True),
               "val": DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0),
               "test": DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)}
    if args.smoke and len(train_ds) < args.batch_size:
        raise ValueError(f"smoke test needs at least {args.batch_size} training patches, got {len(train_ds)}")
    split = {"seed": args.seed, "target_mpp": TARGET_MPP, "panel": PANEL,
             "train_patches": len(train_items), "validation_patches": len(val_items), "test_patches": len(test_items),
             "train_samples": sorted({x["sample"] for x in train_items}),
             "validation_samples": sorted({x["sample"] for x in val_items}),
             "test_samples": sorted({x["sample"] for x in test_items}),
             "sampling_modes": ["HE+4markers", "HE+8markers", "HE+12markers"],
             "loss_mask": "measured targets only; visible channels excluded; DAPI excluded only in HE+DAPI",
             "bone_marrow_sample_filter": "sample name starts with H" if args.bone_marrow_h_only else "all manifest samples",
             "all_selected_patches_used_for_training": bool(args.train_all_patches),
             "independent_validation_test": not args.train_all_patches}
    if args.reference_split:
        reference_split = json.loads(Path(args.reference_split).read_text())
        for key in ("panel","seed","train_samples","validation_samples","test_samples","train_patches","validation_patches","test_patches"):
            if split[key] != reference_split[key]:raise ValueError("Ablation reference split mismatch: "+key)
    (out / "split.json").write_text(json.dumps(split, indent=2))
    print(json.dumps({"architecture": "HistologyProteomicsModel", "runner": "shared_runner", "init_checkpoint": args.init_checkpoint, "resume": args.resume, "outputs": len(PANEL), "output_names": PANEL,
                      "trainable_parameters": sum(p.numel() for p in trainable), "device": str(device),
                      "patches": split["train_patches"], "batch_size": args.batch_size,
                      "virtues_markers": virtues_names}, indent=2), flush=True)
    start_epoch, best, bad, history = 1, -1e9, 0, []
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            opt.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scheduler.T_max = args.epochs
            if "scaler" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler"])
            best = checkpoint.get("best_score", best)
            bad = checkpoint.get("bad_epochs", 0)
            history = checkpoint.get("history", [])
        else:
            print("Resume checkpoint contains weights only; optimizer and scheduler will restart", flush=True)
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        if start_epoch > args.epochs:
            raise ValueError(f"checkpoint is already at epoch {start_epoch - 1}; set --epochs higher to continue")
            if device.type == "cuda" and rng.get("cuda"):
                torch.cuda.set_rng_state_all(rng["cuda"])
        rng = checkpoint.get("rng_state")
        if rng:
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])

    startup_checks = []
    def run(loader, training, epoch, task="he_dapi"):
        model.train(training)
        loader.dataset.set_epoch(epoch)
        if not training:
            loader.dataset.eval_task = task
        he_model.eval()
        total, pccs = [], []
        pcc_window = deque(maxlen=max(1, args.log_every_steps))
        run_started = time.time()
        total_steps = len(loader)
        for step, batch in enumerate(loader, 1):
            he = batch["he"].to(device); visible = batch["visible"].to(device); supervised = batch["supervised"].to(device)
            target = batch["target"].to(device); codex = batch["codex"].to(device)
            vis_virtues = batch["visible_virtues"].to(device)
            with torch.set_grad_enabled(training), torch.autocast(device_type="cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                hf = extract_he_features(he_model, he[:, :3], device, False)
                sf = online_sp_features_batch(virtues, channel_ids_small, codex, vis_virtues, batch["q999_virtues"], device)
                logits = model(he, channel_mask=~visible.bool(), he_features=hf, sp_features=sf, return_logits=True)
                criterion, mse = loss(logits, target, supervised, weights)
                if training:
                    finite_loss = bool(torch.isfinite(criterion).all().item())
                    opt.zero_grad(set_to_none=True)
                    if finite_loss:
                        if scaler.is_enabled():
                            scaler.scale(criterion).backward()
                            scaler.unscale_(opt)
                        else:
                            criterion.backward()
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
                        finite_grad = bool(torch.isfinite(grad_norm).all().item())
                        if finite_grad:
                            if scaler.is_enabled():
                                scaler.step(opt); scaler.update()
                            else:
                                opt.step()
                        else:
                            if scaler.is_enabled():scaler.update()
                            print(json.dumps({"event": "skip_nonfinite_grad", "epoch": epoch, "step": step}), flush=True)
                    else:
                        if scaler.is_enabled(): scaler.update()
                        print(json.dumps({"event": "skip_nonfinite_loss", "epoch": epoch, "step": step}), flush=True)
            if training and epoch == start_epoch and step <= args.startup_check_steps:
                check = {"event":"startup_training_check","epoch":epoch,"step":step,"loss":float(criterion.detach()),"finite_loss":finite_loss,"finite_gradient":bool(finite_grad) if finite_loss else False,"gradient_norm":float(grad_norm) if finite_loss else None,"he_feature_shape":list(hf.shape),"he_frozen":not any(p.requires_grad or p.grad is not None for p in he_model.parameters()),"virtues_frozen":not any(p.requires_grad or p.grad is not None for p in virtues.parameters()),"gpu_peak_allocated_gb":torch.cuda.max_memory_allocated(device)/(1024**3),"gpu_peak_reserved_gb":torch.cuda.max_memory_reserved(device)/(1024**3)}
                if not (check["finite_loss"] and check["finite_gradient"] and check["gradient_norm"]>0 and check["he_frozen"] and check["virtues_frozen"] and check["he_feature_shape"]==[he.shape[0],256,1536]):raise RuntimeError("Ablation startup check failed: "+json.dumps(check))
                startup_checks.append(check);(out/"startup_checks.json").write_text(json.dumps(startup_checks,indent=2));print(json.dumps(check),flush=True)
            if torch.isfinite(criterion).all():
                total.append(float(criterion.detach()))
            should_log = training and args.log_every_steps > 0 and (step == 1 or step % args.log_every_steps == 0 or step == total_steps)
            pred_flat = logits.detach().float().flatten(2)
            gt_flat = target.detach().float().flatten(2)
            mask = supervised.bool()
            pred_centered = pred_flat - pred_flat.mean(dim=-1, keepdim=True)
            gt_centered = gt_flat - gt_flat.mean(dim=-1, keepdim=True)
            numerator = (pred_centered * gt_centered).sum(dim=-1)
            denominator = torch.sqrt(pred_centered.square().sum(dim=-1) * gt_centered.square().sum(dim=-1)).clamp_min(1e-12)
            pcc_values = (numerator / denominator)[mask]
            pcc_values = pcc_values[torch.isfinite(pcc_values)]
            batch_pcc = float(pcc_values.mean().item()) if pcc_values.numel() else None
            if batch_pcc is not None:
                pccs.append(batch_pcc)
                pcc_window.append(batch_pcc)
            if should_log:
                elapsed = time.time() - run_started
                print(json.dumps({"event": "step", "phase": "train", "epoch": epoch,
                                  "step": step, "total_steps": total_steps,
                                  "loss_window_mean": float(np.mean(total[-args.log_every_steps:])),
                                  "batch_pcc": batch_pcc,
                                  "mean_pcc": float(np.mean(pcc_window)) if pcc_window else None,
                                  "elapsed_seconds": round(elapsed, 1),
                                  "steps_per_second": round(step / max(elapsed, 1e-6), 4)}), flush=True)
        return float(np.mean(total)), float(np.mean(pccs)) if pccs else float("nan")

    for epoch in range(start_epoch, (1 if args.smoke else args.epochs) + 1):
        train_ds.set_epoch(epoch)
        train_loss, train_pcc = run(loaders["train"], True, epoch)
        val_metrics = {}
        if args.train_all_patches:
            score = train_pcc
        else:
            for task in ("fixed4", "fixed8", "fixed12"):
                val_metrics[task] = run(loaders["val"], False, 0, task)
            score = float(np.nanmean([x[1] for x in val_metrics.values()]))
        scheduler.step()
        row = {"epoch": epoch, "train_loss": train_loss, "train_pcc": train_pcc,
               "validation": {k: {"loss": v[0], "pcc": v[1]} for k, v in val_metrics.items()},
               "validation_macro_pcc": score if not args.train_all_patches else None,
               "train_macro_pcc_for_checkpoint_selection": score if args.train_all_patches else None,
               "lr": scheduler.get_last_lr()[0]}
        history.append(row); print(json.dumps(row), flush=True)
        improved = score > best
        if improved:
            best, bad = score, 0
        else: bad += 1
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "metrics": row, "best_score": best,
                 "bad_epochs": bad, "history": history,
                 "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                               "torch": torch.get_rng_state(),
                               "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []},
                 "config": split | {"architecture": "HistologyProteomicsModel",
                                    "runner": "shared_runner",
                                    "init_checkpoint": args.init_checkpoint, "he_backbone": args.he_backbone, "he_encoder": he_metadata}}
        torch.save(state, out / "last.pt")
        if improved:
            torch.save(state, out / "best.pt")
        if bad >= args.patience and not args.smoke: break
    best_state = torch.load(out / "best.pt", map_location="cpu", weights_only=False); model.load_state_dict(best_state["model"])
    test_metrics = ({task: run(loaders["test"], False, 0, task) for task in ("fixed4", "fixed8", "fixed12")}
                    if not args.train_all_patches else {})
    (out / "history.json").write_text(json.dumps(history, indent=2))
    (out / "test_metrics.json").write_text(json.dumps({"best_epoch": best_state["epoch"], "metrics": test_metrics,
        "note": "No independent validation/test set: all selected patches were used for training." if args.train_all_patches else None}, indent=2))


if __name__ == "__main__":
    main()
