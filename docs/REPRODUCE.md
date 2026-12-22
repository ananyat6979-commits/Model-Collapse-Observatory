# Reproduce the measurements

Run every command from the repository root, after the setup in the [README](../README.md#run-it).

## Run Phase 4 signal analysis

```bash
python phase4_analysis/early_warning.py \
  --measurements phase3_measurements/results/all_measurements_merged.json \
  --output-dir phase4_analysis/results_v2
```

## Score a dataset (Phase 5)

Import `phase5_index/rescore_on_kaggle.ipynb` into Kaggle and follow its first cell, or
run the steps yourself. They need the baseline corpus, the reference pack and the G0 and
G3 outputs of Phase 2.

```bash
python phase5_index/holdout.py
python phase5_index/measure_anchors.py
python create_mixtures.py && python score_mixtures.py
python phase5_index/run_dataset.py --dataset wikipedia_holdout   # negative control
python phase5_index/run_dataset.py --dataset tinystories         # known synthetic
python phase5_index/run_dataset.py --dataset c4
python phase5_index/run_dataset.py --dataset pile_cc
```

## Reproduce R=0.5 vs R=0.25 comparison

```bash
python compare_r05_r025.py   # PPL ratio comparison
python decompose_ppl.py      # ppl_G0 / ppl_Gk decomposition
```

## Reproduce Phase 2 (Kaggle, ~40h GPU)

Phase 2 generation artifacts (checkpoints, synthetic outputs) are stored on
Kaggle Dataset `ananyatiwari0212/mco-phase2-artifacts`. The collapse manifest
is committed at `phase2_simulation/collapse_manifest.json`.

To re-run: use `phase3_measurements/kaggle_measurement_notebook.py` on Kaggle
with GPU T4 x2, Internet ON, dataset mounted.

## Reference Pack

All Phase 1 baseline artifacts are bundled into a single portable file:

```
phase1_baseline/reference_pack.pkl
SHA-256: d7e2d6c611aa7b9a47f628a328c0729488229515470bf209aec31404fe4905f1
```

Contains: PCA transform (20 components), KDE bandwidth, tail threshold (7.4914,
frozen), baseline embeddings, encoder ID, corpus statistics.

Verified idempotent: `python phase1_baseline/run.py --seed 42` produces identical
SHA-256 on two consecutive runs.
