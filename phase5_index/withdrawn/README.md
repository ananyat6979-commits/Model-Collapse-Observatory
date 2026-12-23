# Withdrawn index results

These scores were published until December 2026 and are kept for the record. Do not use them.

1. **KL divergence** was smoothed with the sum of the baseline probabilities (0.897) instead of the token count (597,431). Every word got nearly the same baseline probability, so the value was a constant minus the entropy.
2. **The perplexity anchor** for G3 (2.73) was `ppl_G0 / ppl_Gk`, while datasets are scored with `44.44 / ppl_G0`. In that unit G0 is at 1.53 and G3 at 8.43.
3. **Type-token ratio** falls as a sample grows. The anchors came from 5,000 documents and the datasets from 1,000.
4. **The weights** were 0.865 for three signals. The measured effect sizes are different.
5. **The held-out human text** was drawn from the corpus that defines the baseline.
6. **The 95% interval** was a fixed 0.20 on each side, not a measurement.
7. **The Pile entry** could come from a fallback dataset that was not filtered to Pile-CC.

The code is corrected, and the [new scores](../INDEX_SCHEMA.md#comparison-table-december-2026) replace these.

`zero_at_untouched_model.json` is newer. It holds the first run of EXP-008 in the [experiment log](../../references/experiment_log.md), which used the corrected code and an index with another zero point.
