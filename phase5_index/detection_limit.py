"""
How much collapsed text does a dataset need before the index notices it?

Mixes unseen Wikipedia articles with G3 text and scores every mixture like a dataset, 40
draws for each share. None of the texts was used for the anchors or for the calibration
mixtures. A draw counts as noticed when its index is higher than 95% of the draws
without collapsed text.

Usage:
    python phase5_index/detection_limit.py    # about 10 minutes on 4 CPU cores
"""

import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase5_index.measure_anchors import split_generated
from phase5_index.run_dataset import (G3_FILE, N_SAMPLES, SEED, chosen_for_ppl, compute_composite, load_anchors,
                                      load_pack, measure_lexical, perplexities, read_jsonl, summarize_ppl)

HUMAN_FILE = Path("phase5_index/holdout/detection.jsonl")
OUTPUT = Path("phase5_index/detection_limit.json")
SHARES = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.0)
DRAWS = 40


def one_thread() -> None:
    import torch
    torch.set_num_threads(1)


def ppl_by_text(texts: list[str], processes: int = 4) -> dict[str, float]:
    parts = [texts[i::processes] for i in range(processes)]
    with ProcessPoolExecutor(processes, mp_context=get_context("spawn"), initializer=one_thread) as pool:
        values = list(pool.map(perplexities, parts))
    assert [len(p) for p in parts] == [len(v) for v in values], "a text has no perplexity"
    return {text: ppl for part, ppls in zip(parts, values) for text, ppl in zip(part, ppls)}


def summary(indexes: dict[float, list[float]]) -> list[dict[str, float]]:
    """Mean, middle 90% and the share of draws above 95% of the draws without collapsed text."""
    limit = np.percentile(indexes[0.0], 95)
    return [{"share": share, "index": round(float(np.mean(values)), 4),
             "p05": round(float(np.percentile(values, 5)), 4), "p95": round(float(np.percentile(values, 95)), 4),
             "noticed": round(float(np.mean(np.array(values) > limit)), 3)} for share, values in indexes.items()]


def main() -> None:
    pack, anchors = load_pack(), load_anchors()
    human = [d["text"] for d in read_jsonl(HUMAN_FILE)]
    collapsed = split_generated(read_jsonl(G3_FILE))[2]
    ppl = ppl_by_text(human + collapsed)
    rng = random.Random(SEED)
    indexes: dict[float, list[float]] = {share: [] for share in SHARES}
    for share, values in indexes.items():
        n = round(N_SAMPLES * share)
        for _ in range(DRAWS):
            docs = rng.sample(human, N_SAMPLES - n) + rng.sample(collapsed, n)
            rng.shuffle(docs)
            ppls = summarize_ppl([ppl[docs[i]] for i in chosen_for_ppl(len(docs))], pack)
            values.append(compute_composite(measure_lexical(docs, pack), ppls, anchors)[0])
    rows = summary(indexes)
    OUTPUT.write_text(json.dumps({"documents": N_SAMPLES, "draws": DRAWS, "seed": SEED, "shares": rows,
                                  "indexes": {f"{share:g}": values for share, values in indexes.items()}}, indent=1) + "\n",
                      encoding="utf-8")
    print(f"{'share':>6} {'index':>7} {'middle 90%':>16} {'noticed':>8}")
    for r in rows:
        print(f"{r['share']:>6.0%} {r['index']:>7.3f} {r['p05']:>8.3f}-{r['p95']:.3f} {r['noticed']:>8.0%}")


if __name__ == "__main__":
    main()
