"""
Measure the two ends of the contamination index.

0 is human text, unseen Wikipedia articles from phase5_index/holdout.py, and 1 is the
text of the third generation trained at R=0.5 (G3). Both are measured with the
functions, sample size and units that score a dataset. The weight of a signal is its
per-document effect size, human against G3 (r = |z| / sqrt(n) of a Mann-Whitney test).

Usage:
    python phase5_index/measure_anchors.py
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase3_measurements.layers.lexical import compute_kl_divergence
from phase5_index.run_dataset import (ANCHORS_FILE, G3_FILE, N_SAMPLES, SEED, load_encoder, load_pack,
                                      measure_lexical, measure_ppl, read_jsonl)

HUMAN_FILE = Path("phase5_index/holdout/anchors.jsonl")


def split_generated(docs, n=N_SAMPLES, seed=SEED):
    """Three sets without a shared document: for the anchors, for the mixtures, and the rest."""
    order = random.Random(seed).sample(range(len(docs)), 2 * n)
    taken = set(order)
    return ([docs[i]["text"] for i in order[:n]], [docs[i]["text"] for i in order[n:]],
            [d["text"] for i, d in enumerate(docs) if i not in taken])


def effect_r(a, b):
    u, _ = stats.mannwhitneyu(a, b, alternative="two-sided")
    n1, n2 = len(a), len(b)
    z = (u - n1 * n2 / 2) / np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    return round(float(abs(z) / np.sqrt(n1 + n2)), 3)


def per_document(docs, kl_dists):
    docs = [d for d in docs if d.split()]
    ttr = [len(set(d.split())) / len(d.split()) for d in docs]
    kl = [compute_kl_divergence([d], kl_dists["unigram_distribution"], kl_dists["unigram_total_tokens"],
                                kl_dists["laplace_alpha"]) for d in docs]
    return ttr, kl


def anchors_from(lexical, ppl, per_doc):
    """Each argument holds the human value and the G3 value."""
    ends = {
        "lexical_ttr": [m["ttr"] for m in lexical],
        "lexical_kl": [m["kl_div_1gram"] for m in lexical],
        "ppl_predictability": [m["ppl_ratio_vs_baseline"] for m in ppl],
    }
    effects = {
        "lexical_ttr": effect_r(*(ttr for ttr, _ in per_doc)),
        "lexical_kl": effect_r(*(kl for _, kl in per_doc)),
        "ppl_predictability": effect_r(*(m["ppl_per_sample"] for m in ppl)),
    }
    return {k: {"human": human, "g3": g3, "effect_r": effects[k]} for k, (human, g3) in ends.items()}


def main():
    pack = load_pack()
    _, device = load_encoder(pack)
    lexical, ppl, per_doc = [], [], []
    for docs in ([d["text"] for d in read_jsonl(HUMAN_FILE)], split_generated(read_jsonl(G3_FILE))[0]):
        lexical.append(measure_lexical(docs, pack))
        ppl.append(measure_ppl(docs, pack, device))
        per_doc.append(per_document(docs, pack["kl_distributions"]))

    anchors = anchors_from(lexical, ppl, per_doc)
    with open(ANCHORS_FILE, "w", encoding="utf-8") as f:
        json.dump(anchors, f, indent=2)
    print(json.dumps(anchors, indent=2))


if __name__ == "__main__":
    main()
