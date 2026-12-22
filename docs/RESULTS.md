# Full results

These tables report means, as first published. A few G0 samples score above 100 and pull its mean up to 29.01, while its median is 14.21, so the [README](../README.md) uses medians.

The percentage drops from G0 in these tables include the effect of fine-tuning on Wikipedia. The README covers the control run that measures it.

## Phase 3: Signal Detection (R=0.5, k=0→4)

**Corpus-level measurements:**

| Signal | G0 | G1 | G2 | G3 | G4 | Direction | Monotonic |
|---|---|---|---|---|---|---|---|
| ppl_Gk | 29.01 | 4.31 | 2.60 | 1.92 | 1.77 | ↓ | ✓ |
| TTR (corpus) | 0.112 | 0.077 | 0.064 | 0.058 | 0.056 | ↓ | ✓ |
| Zipf alpha | 1.034 | 1.171 | 1.250 | 1.291 | n/a | ↑ | ✓ |
| Entropy (1gram) | 10.54 | 10.45 | 10.27 | 10.22 | n/a | ↓ | ✓ |
| Cosine distance | 0.966 | 0.969 | 0.965 | 0.965 | 0.962 | ↓ | ✓ |
| Tail mass (G0-rel) | 0.020 | 0.056 | 0.056 | 0.056 | 0.054 | ↑ | ✗ |
| Semantic coverage | 0.000 | 0.000 | 0.000 | 0.000 | 0.645 | n/a | ✗ |

**Per-document distributions (Mann-Whitney, G0 vs Gk, Bonferroni p < 0.0017, 6 tests):**

![Figure 1: ppl_Gk distributions across collapse generations](../plots/figures/fig1_ppl_gk_distributions.png)

| Signal | G0 mean | G3 mean | effect_r | p |
|---|---|---|---|---|
| ppl_Gk | 29.01 | 1.92 | 0.852 | <0.001 |
| TTR (per-doc) | 0.689 | 0.352 | 0.688 | <0.001 |

For ppl_Gk, effect_r is 0.747 (G1), 0.825 (G2) and 0.852 (G3). The distributions overlap a little: about 10% of G0 texts score below the highest G3 text.

## Phase 3: Signal Detection Across Collapse Generations (R=0.5, DistilGPT-2)

| Signal | G0 | G1 | G2 | G3 | G4 | effect_r | p |
|---|---|---|---|---|---|---|---|
| ppl_Gk | 29.01 | 4.31 | 2.60 | 1.92 | 1.77 | 0.852 | <0.001 |
| TTR (per-doc) | 0.689 | 0.481 | 0.395 | 0.352 | n/a | 0.688 | <0.001 |
| Zipf alpha | 1.034 | 1.171 | 1.250 | 1.291 | n/a | n/a† | n/a |
| Entropy (1gram) | 10.54 | 10.45 | 10.27 | 10.22 | n/a | n/a† | n/a |

† No per-sample distribution available; point estimate only. effect_r and p compare G0 with G3.

## Phase 3: R=0.5 vs R=0.25 Decomposition: The Ratio Confound

![Figure 2: The ratio confound, ppl_Gk correctly orders contamination severity; the ratio does not](../plots/figures/fig2_ratio_confound.png)

| Gen | ppl_Gk (R=0.5) | ppl_Gk (R=0.25) | ppl_G0 (R=0.5) | ppl_G0 (R=0.25) |
|---|---|---|---|---|
| G1 | 4.31 | 4.89 | 8.22 | 10.51 |
| G2 | 2.60 | 3.23 | 6.73 | 9.72 |
| G3 | 1.92 | 2.65 | 5.27 | 9.29 |

ppl_Gk (collapse self-confidence) correctly shows R=0.5 collapses more than R=0.25 at every generation (Mann-Whitney effect_r=0.110, 0.240 and 0.396 for G1, G2 and G3; p=0.03 for G1, p<0.001 for G2 and G3). The PPL inversion ratio (ppl_G0/ppl_Gk) does not preserve this ordering, even with a domain-matched reference model, the ratio still inverts (see [`analyze_wiki_ref.py`](../analyze_wiki_ref.py)). This is because as collapse deepens, generated text becomes predictable to all models, including the reference, causing ppl_G0 to fall alongside ppl_Gk. **Use ppl_Gk directly, not the ratio, for cross-condition comparisons.**

## Scale Generalization: LLaMA-3.2-1B

![Figure 3: ppl_Gk collapse across model scales](../plots/figures/fig3_scale_comparison.png)

| Gen | ppl_Gk (DistilGPT-2, 82M) | ppl_Gk (LLaMA-3.2-1B) |
|---|---|---|
| G0 | 29.01 | 5.66 |
| G1 | 4.31 (−85.1%) | 4.57 (−19.3%) |
| G2 | 2.60 (−91.0%) | 3.88 (−31.4%) |
| G3 | 1.92 (−93.4%) | 3.65 (−35.6%) |

ppl_Gk decreases monotonically at both scales (direction confirmed). Collapse magnitude is substantially attenuated at 1B scale (35.6% vs 93.4% total drop) and distribution overlap is greater (effect_r=0.558 at LLaMA-1B G0-vs-G3 vs 0.852 at DistilGPT-2). LLaMA was fine-tuned for 1,000 steps per generation vs DistilGPT-2's 3,000, this training-budget difference confounds the scale comparison and is not yet resolved. Treat this as directional evidence, not confirmed scale generalization.
