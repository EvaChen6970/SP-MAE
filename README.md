# ViP-MAE

This repository contains the model, training and inference code, and the cell-phenotyping evaluation utilities used in the paper. It contains source code and example configuration only. It does not include tissue images, cell annotations, manifests with sample-level paths, trained checkpoints, foundation-model weights, or experiment outputs.

## Install

Use Python 3.10 or newer with a PyTorch build compatible with your CUDA version. Install the base project with `pip install -e .`. Install the optional downstream dependencies with `pip install -e ".[downstream]"` when running cell-phenotyping utilities.

Foundation-model weights and their source repositories are distributed separately by their respective providers. Configure their locations through environment variables such as `VIRTUES_ROOT`, `VIRTUES_CONFIG`, `VIRTUES_WEIGHTS`, `VIRTUES_MARKER_MAP`, `VIRTUES_MARKER_EMBEDDINGS`, `UNI2H_CHECKPOINT`, and `HOPTIMUS0_CHECKPOINT`.

## Prepare data

Provide a paired H&E and spatial-protein manifest and patch cache using the formats consumed by the dataset adapters. Set the relevant paths in your shell or a local, untracked `.env` file. The example configurations use environment-variable placeholders and contain no machine-specific directories.

Common variables are `VIPMAE_GLIOMA_MANIFEST`, `VIPMAE_HNSCC_MANIFEST`, `VIPMAE_BM_MANIFEST_ROOT`, `VIPMAE_PATCH_CACHE`, `VIPMAE_BM_ROOT`, `VIPMAE_BM_SOURCE`, `VIPMAE_CRC_ROOT`, and `VIPMAE_CRC_MANIFEST`. Use local split files for sample-level assignments; do not add manifests, annotation exports, or sample lists to this repository.

## Train and infer

```bash
python scripts/train.py --config configs/glioma.yaml -- --help
python scripts/infer.py --config configs/glioma.yaml -- --run runs/your_run --out outputs/predictions
```

Replace the example config with the cohort-specific config and provide the required local data, cache, and checkpoint paths. See `workflows/` and `src/vipmae_final/data/` for the supported data adapters.

## Cell phenotyping

The `downstream/` directory contains scripts for preparing cell-region inputs, extracting per-cell protein features, fitting the classifier on training cells, and scoring held-out cells. Inputs such as segmentation masks, annotation tables, prediction arrays, and split manifests must be prepared locally. The downstream README describes the expected inputs and command-line flow without embedding sample-specific paths.

## Reproducibility notes

Exact reproduction requires access to the cited datasets, the corresponding annotation/segmentation resources, and the external foundation-model weights. Paths and split manifests are supplied by the user at runtime.
