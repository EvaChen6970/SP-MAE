# Cell phenotyping evaluation

These scripts evaluate cell labels from per-cell spatial-protein profiles. They expect user-supplied prediction arrays, a cell-region table, phenotype labels, and train/validation/test split metadata. The repository does not contain those inputs or sample-level paths.

## Workflow

1. Prepare a local project configuration describing the dataset, marker panel, reference regions, and split files.
2. Prepare or import the reference cell regions and labels with the relevant `prepare_*` script.
3. Extract within-region marker means from measured or predicted protein channels.
4. Fit the class-balanced classifier on training cells, choose regularization on validation cells, then score the locked test cells with `phenotype.py`.

Set `VIPMAE_PROJECT_ROOT` to the repository root when running scripts from another working directory. Pass all manifests, annotations, arrays, checkpoints, and output locations as command-line arguments or local configuration values. Keep those files outside version control.

The HNSCC cell regions are estimated from the nuclear channel and matched to user-provided phenotype annotations. Inspect the resulting region-to-label matches before interpreting metrics.
