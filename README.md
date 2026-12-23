# Model Collapse Observatory

When a language model is trained on text that a model wrote, its output is expected to narrow. I fine-tuned DistilGPT-2 on Wikipedia mixed with its own output for several generations and measured what changed.

The clearest signal was perplexity: how predictable the model finds the text it has just written. It fell steeply in the first generation. A control run then showed that most of that fall comes from training on Wikipedia at all.

[Full results](docs/RESULTS.md) · [Experiment log](references/experiment_log.md) · [Scope](SCOPE.md) · [Withdrawn scores](phase5_index/withdrawn/README.md)

## The control run

Each dot is one text the model wrote, 200 per row. The magenta row is the control. It had the same training budget as the row below it and saw no model output.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/figures/perplexity-small-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/figures/perplexity-small-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/perplexity-dark.svg">
  <img src="docs/figures/perplexity-light.svg" alt="Perplexity of 200 samples per condition. Median 14.2 before fine-tuning, 5.3 after Wikipedia alone, 4.2 after Wikipedia mixed with the model's own output." width="100%">
</picture>

Wikipedia alone accounts for 89% of the fall between the medians, or 95% if you use the means. The means are higher because a few texts from the untrained model score above 100. The remaining gap between the lower two rows is small and unlikely to be chance across these samples (Mann-Whitney p < 0.001, effect size 0.22).

## A quarter or half model output

I repeated the experiment with less synthetic text. Both runs had the same number of training steps, so the difference between the columns is not explained by the amount of fine-tuning. The number under each row is its median.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/figures/ratio-small-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/figures/ratio-small-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/ratio-dark.svg">
  <img src="docs/figures/ratio-light.svg" alt="Median perplexity by generation. With a quarter of the training text written by the model: 4.7, 2.9, 2.3. With half: 4.2, 2.3, 1.8." width="100%">
</picture>

With half the training text synthetic, perplexity was lower at every generation. The effect size grows from 0.11 in the first generation to 0.40 in the third.

The fall from one generation to the next is harder to read. Each generation continues training from the one before, so the third has had three times as many steps as the first, and I only have a Wikipedia-only control for the first.

## How much collapsed text it takes

The contamination index places a sample between two ends. Zero is Wikipedia articles that no other step used, and one is the third generation of the half-synthetic run. It combines the share of distinct words, the divergence from Wikipedia and the perplexity under the original model.

I mixed other articles with third-generation text and scored 40 mixtures of 1,000 documents for each share. Each dot is one mixture. The line is the limit that 38 of the 40 mixtures without collapsed text stay under.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/figures/detection-small-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/figures/detection-small-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/detection-dark.svg">
  <img src="docs/figures/detection-light.svg" alt="Index of 40 mixtures per share of collapsed text. The limit was passed by 5 of 40 mixtures at 2%, 24 at 5%, and all 40 at 10%, 20% and 30%." width="100%">
</picture>

With 5% collapsed text, 24 of 40 mixtures passed the limit. With 10%, all of them did.

This holds inside Wikipedia only. For other text the index follows the style as much as the author:

| Text | Written by | Index |
| --- | --- | ---: |
| Wikipedia, more unseen articles | people | 0.02 |
| The Pile, Common Crawl part | unknown | 0.13 |
| C4, web pages | unknown | 0.16 |
| Simple English Wikipedia | people | 0.18 |
| DistilGPT-2 before any fine-tuning | a model | 0.30 |
| Children's books from before 1919 | people | 0.35 |
| TinyStories | GPT-3.5 and GPT-4 | 0.63 |

Children's books score higher than the untouched model, so the index cannot tell who wrote a text of another kind. My first version put zero at the untouched model and did not move until more than half of a mixture was collapsed text. The [experiment log](references/experiment_log.md) has both versions.

## Other measurements

- **Vocabulary.** The share of distinct words per document fell from 0.689 to 0.352 by the third generation (effect size 0.69).
- **A larger model.** LLaMA-3.2-1B moved the same way but much less, from a median of 5.4 to 3.4. It was trained for 1,000 steps per generation and DistilGPT-2 for 3,000, so the two sizes are not directly comparable.
- **Perplexity ratio.** Dividing the original model's perplexity by the trained model's was my first choice of signal. It ranks the 25% run as more collapsed than the 50% run, so I stopped using it to compare runs.
- **Semantic coverage and tail mass.** Neither gave a usable signal at this scale.

## Withdrawn

In December 2026 I withdrew every KL divergence value and every contamination index score published until then, because the code that produced them was wrong. The [withdrawal note](phase5_index/withdrawn/README.md) lists each error. The scores above come from the corrected code.

## Limits

- One training run per condition. The tests above compare texts within those runs and say nothing about how much a second run would differ.
- English Wikipedia only, 5,000 documents, mostly an 82M model.
- DistilGPT-2 was pretrained on web text, so moving to Wikipedia is itself a change of domain.
- None of this detects synthetic text in a real web dataset.

## Run it

```bash
git clone https://github.com/ananyat6979-commits/Model-Collapse-Observatory
cd Model-Collapse-Observatory
pip install -r requirements.txt
python -m pytest
python full_statistical_tests.py
```

The last command recomputes the tests from the saved samples. Neither it nor the index needs a GPU. Training again takes about 40 GPU hours on Kaggle. [Every step](docs/REPRODUCE.md)

| Path | What it holds |
| --- | --- |
| [`phase1_baseline`](phase1_baseline) | Wikipedia sample and its baseline measurements |
| [`phase2_simulation`](phase2_simulation) | Training record for each generation. The checkpoints are on Kaggle |
| [`phase3_measurements`](phase3_measurements) | Measurement code and per-sample results |
| [`phase4_analysis`](phase4_analysis) | Which signal moves first |
| [`phase5_index`](phase5_index) | Contamination index and how much collapsed text it needs |

## Citation

```
@misc{mco2026,
  title   = {Model Collapse Observatory: Early Warning Signals for
             Distributional Collapse in Synthetic Data Contamination},
  author  = {Ananya Tiwari},
  year    = {2026},
  url     = {https://github.com/ananyat6979-commits/Model-Collapse-Observatory}
}
```

## License

Code: MIT, see [LICENSE](LICENSE). Measurement artifacts (reference_pack.pkl, results JSON): CC BY 4.0, not covered by that file.
Wikipedia corpus used under CC BY-SA 3.0 (Wikimedia Foundation). The C4 sample in `phase5_index/c4_calibration/` is third-party web text (C4 is distributed under ODC-BY); neither licence above covers it.
