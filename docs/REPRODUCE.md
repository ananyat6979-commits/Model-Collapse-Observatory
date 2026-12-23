# Reproduce the measurements

Run every command from the repository root, after the setup in the [README](../README.md#run-it).

## Run Phase 4 signal analysis

```bash
python phase4_analysis/early_warning.py \
  --measurements phase3_measurements/results/all_measurements_merged.json \
  --output-dir phase4_analysis/results_v2
```

## Score a dataset (Phase 5)

No GPU is needed. Everything that is not in the repository comes from public datasets.
The times are for 4 CPU cores.

```bash
python phase1_baseline/corpus/ingest_hf.py --output-dir phase1_baseline/corpus # 3 minutes
python phase1_baseline/run.py --skip-existing                  # reference pack, 8 minutes
python phase5_index/holdout.py                                 # Wikipedia articles outside the corpus
python phase5_index/measure_anchors.py                         # the two ends of the index, 1 minute
python create_mixtures.py && python score_mixtures.py          # 6 minutes
python phase5_index/run_dataset.py --dataset wikipedia_holdout # negative control, 1 minute
python phase5_index/detection_limit.py                         # 8 minutes
```

The other datasets are `simple_wikipedia`, `childrens_books`, `tinystories`, `c4`,
`pile_cc` and `untouched_model`. The text of the untouched model is in the repository.
`python phase2_simulation/generate_g0.py` writes it again, and `--check` compares it with
the statistics saved for the original.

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

The pack stores the time it was built, so its hash is different after every build. A
rebuild on Linux in December 2026 gave the same corpus hash, the same explained variance
(0.343552) and dimensionality (211), and a tail threshold of 7.49143.
