# MCO Contamination Index: Public Schema v1.0

This document defines the schema for contamination index entries,
the minimum reproducibility bar for new submissions, and the methodology
for interpreting scores.

---

## Index Entry Schema

```json
{
  "dataset_name": "string- canonical HuggingFace dataset ID or descriptive name",
  "dataset_version": "string- version tag or date",
  "dataset_source_url": "string- publicly accessible URL",
  "ground_truth": "string- known/unknown/partial + description",
  "sample_size": "integer- number of documents scored",
  "sample_strategy": "string- how documents were sampled",
  "measurement_date": "string- YYYY-MM-DD",
  "encoder_id": "string- HuggingFace model ID of frozen reference encoder",
  "reference_model": "string- model used for PPL inversion measurement",

  "scores": {
    "ttr": "float- type-token ratio of sampled documents",
    "entropy_1gram": "float- unigram Shannon entropy (bits)",
    "kl_div_1gram": "float- KL(generated || Wikipedia baseline) in bits",
    "avg_pairwise_cos_dist": "float- avg cosine distance in encoder space",
    "semantic_coverage": "float- NN coverage vs Wikipedia baseline embeddings",
    "mean_ppl_under_g0": "float- mean perplexity under reference model",
    "ppl_ratio_vs_baseline": "float- baseline_ppl / dataset_ppl",
    "composite_contamination_index": "float- weighted composite, 0-1"
  },

  "component_scores": {
    "lexical_ttr": "float- 0-1, normalized TTR contamination signal",
    "lexical_kl": "float- 0-1, normalized KL divergence signal",
    "ppl_predictability": "float- 0-1, normalized PPL ratio signal"
  },

  "signal_weights_used": {
    "lexical_ttr": "float- effect_r of the anchors",
    "lexical_kl": "float- effect_r of the anchors",
    "ppl_predictability": "float- effect_r of the anchors"
  },

  "calibration_anchors": "object- contents of phase5_index/anchors.json",

  "caveats": ["array of strings- required"],
  "full_measurements": "object- raw layer outputs for reproducibility"
}
```

---

## What "Composite Contamination Index" Means

The composite index is a **normalized signal strength**, not a calibrated probability.

A value of 0.0 means that on every signal the sample is at least as far from collapse
as Wikipedia articles that the framework has never seen.

A value of 1.0 means the dataset's statistical properties match the most collapsed
generation (k=3, R=0.5, DistilGPT-2) from the Phase 3 simulation.

**It does NOT mean X% of the documents are synthetic.** It means the distribution of
the sampled documents has shifted X fraction of the way from human Wikipedia text to
"fully collapsed." A dataset with many short, simple documents may score high
without containing any AI-generated content. A dataset with carefully curated
synthetic content that mimics human writing may score low.

The composite index is an **anomaly detector**, not a classifier.

---

## Calibration Anchors

`phase5_index/measure_anchors.py` measures 1,000 unseen Wikipedia articles and 1,000 G3
texts and writes `phase5_index/anchors.json`. It uses the same functions, the same 60,000
lexical tokens, and the same units as the scoring of a dataset.

**Signal weights** are the per-document effect sizes (effect_r, human against G3) in that
file.

Two measurements are **excluded** from the index:
- semantic coverage: 0.63 for human and 0.64 for collapsed text, so it adds a constant
- tail mass: domain-dependent, not portable across domains

Until December 2026 the zero was the text of the untouched model. EXP-008 in the
[experiment log](../references/experiment_log.md) shows why that hid the first half of
the scale.

---

## Minimum Reproducibility Requirements for New Submissions

To submit a new dataset entry to the contamination index:

1. **Public dataset access.** The dataset must be downloadable from a public URL
   without authentication. HuggingFace Hub datasets are preferred.

2. **Fixed sample.** The submission must specify the exact sampling procedure
   (dataset split, seed, n documents) such that anyone can reproduce the same sample.

3. **Reference pack version.** The measurement must use the Phase 1 reference pack
   at commit hash `d7e2d6c6...` (or a clearly documented alternative baseline).

4. **Encoder must be frozen.** The sentence-transformers encoder
   `all-MiniLM-L6-v2` must be used in eval mode with `requires_grad=False`.
   Using a different encoder produces incomparable results.

5. **Four measurements required.** All four layers (lexical, semantic, tail mass
   with domain-matched baseline, PPL) must be reported even if some are excluded
   from the composite index.

6. **Caveats are mandatory.** Every entry must include at minimum:
   - Calibration model and scale
   - Encoder identity
   - Sample size and strategy
   - Statement that composite index ≠ synthetic fraction

7. **No cherry-picking.** If a dataset is scored, all results must be reported
   regardless of direction. Selective reporting undermines the index's utility.

---

## Limitations and Scope

This index is calibrated against:
- **Model:** DistilGPT-2 (82M parameters)
- **Domain:** English Wikipedia
- **Scale:** 5,000 training documents, 135 tokens each
- **Language:** English only
- **Contamination type:** Token/document-level mixing at fixed ratios

Results **may not generalize** to:
- Models larger than ~1B parameters (different PPL distribution)
- Non-English datasets
- Code, mathematics, or technical domain datasets
- Contamination patterns other than uniform random mixing
- Datasets where human and synthetic text are semantically similar

---

## Ethical Considerations

Publishing contamination scores for datasets produced by specific organizations
requires care:

1. **Report scores, not verdicts.** A high composite index means "statistically
   different from Wikipedia human text", not "this organization used AI."
   Many legitimate causes can raise the score (domain mismatch, writing style,
   topic distribution).

2. **Always include caveats.** Every entry must state the limitations of the
   measurement. Do not publish a score without its uncertainty.

3. **Do not name organizations in the index key.** Name the dataset, not the
   organization. "pile_cc" not "EleutherAI_data."

4. **Threshold for publication.** Do not publish an index entry for a dataset
   unless the negative control (Wikipedia holdout) has passed (composite < 0.25).
   A failed negative control means the framework is not calibrated correctly for
   the current setup and scores would be misleading.

5. **Version all results.** If the framework is updated (new calibration, new
   reference model), scores from previous versions are not comparable. Version
   the index entries alongside the framework version.

---

## Comparison Table (December 2026)

1,000 documents each. The three signals are between 0 (human Wikipedia text) and 1 (G3).

| Text | Written by | Distinct words | Divergence | Predictability | Index |
| --- | --- | ---: | ---: | ---: | ---: |
| Wikipedia, unseen articles | people | 0.04 | 0.02 | 0.00 | 0.02 |
| The Pile, Common Crawl part | unknown | 0.06 | 1.00 | 0.00 | 0.13 |
| C4, web pages | unknown | 0.12 | 1.00 | 0.00 | 0.16 |
| Simple English Wikipedia | people | 0.15 | 0.99 | 0.03 | 0.18 |
| Untouched DistilGPT-2 | model | 0.50 | 0.38 | 0.09 | 0.30 |
| Children's books from before 1919 | people | 0.57 | 1.00 | 0.00 | 0.35 |
| TinyStories | GPT-3.5 and GPT-4 | 1.00 | 1.00 | 0.19 | 0.63 |

The full entries are in [`results`](results). The pilot scores are
[withdrawn](withdrawn/README.md).

Divergence is close to 1 for every text that is not from Wikipedia, whoever wrote it.
Children's books by people score higher than the output of the untouched model. Across
domains the index therefore shows how plain a text is and how far it is from Wikipedia.
It does not show who wrote it.

A score near 0 does NOT confirm that a dataset is human. It means the sample looks like
Wikipedia on these three signals.

---

## Reproduce This Index

```bash
# Clone the repository
git clone https://github.com/ananyat6979-commits/Model-Collapse-Observatory

# Install dependencies
pip install -r requirements.txt

# Prepare the held-out text and the anchors, then score a dataset
python phase5_index/holdout.py
python phase5_index/measure_anchors.py
python phase5_index/run_dataset.py --dataset wikipedia_holdout
python phase5_index/run_dataset.py --dataset c4
python phase5_index/run_dataset.py --dataset pile_cc
```

Reference pack download:
```python
# The reference pack is committed to the repository at:
# phase1_baseline/reference_pack_manifest.json
# SHA-256: d7e2d6c611aa7b9a47f628a328c0729488229515470bf209aec31404fe4905f1
# Re-generate from source: python phase1_baseline/run.py --seed 42 --test-only
```
