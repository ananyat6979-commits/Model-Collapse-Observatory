"""
Text of the untouched model (G0), written again.

The original G0 text exists only in the Kaggle dataset of Phase 2, and its settings were
not recorded. The prompt was recovered from the G3 text, which continues the same 5,000
articles: the first 10 words of an article, cut to 15 tokens, then 120 new tokens. The
sampling was recovered from the statistics saved for G0, which --check compares.

Usage:
    python phase2_simulation/generate_g0.py            # about 15 minutes on 4 CPU cores
    python phase2_simulation/generate_g0.py --check
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase5_index.run_dataset import G0_FILE, chosen_for_ppl, perplexities, read_jsonl

CORPUS = Path("phase1_baseline/corpus/documents.jsonl")
RESULTS = Path("phase3_measurements/results")

SEED = 42
BATCH = 100
PROMPT_WORDS, PROMPT_TOKENS, NEW_TOKENS = 10, 15, 120
SAMPLING = {"do_sample": True, "temperature": 0.9, "top_p": 0.95, "top_k": 50}


def load_writer() -> None:
    """One model per process. One thread each is faster than one process with all threads."""
    global tok, model
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained("distilgpt2", padding_side="left")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("distilgpt2").eval()


def write_batch(number: int, prompts: list[str]) -> list[str]:
    """Every batch has its own seed, so the text does not depend on the number of processes."""
    import torch

    torch.manual_seed(SEED + number)
    batch = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=PROMPT_TOKENS)
    out = model.generate(**batch, max_new_tokens=NEW_TOKENS, pad_token_id=tok.eos_token_id, **SAMPLING)
    print(f"  batch {number} done", flush=True)
    return [t.strip() for t in tok.batch_decode(out, skip_special_tokens=True)]


def generate(texts: list[str]) -> list[str]:
    prompts = [" ".join(t.split()[:PROMPT_WORDS]) for t in texts]
    batches = [prompts[i:i + BATCH] for i in range(0, len(prompts), BATCH)]
    with ProcessPoolExecutor(mp_context=get_context("spawn"), initializer=load_writer) as pool:
        return [text for part in pool.map(write_batch, range(len(batches)), batches) for text in part]


def check(texts: list[str]) -> None:
    """Prints the statistics saved for the original G0 text next to those of this copy."""
    from phase3_measurements.layers.lexical import measure

    def saved(name: str) -> dict:
        return json.loads((RESULTS / name).read_text(encoding="utf-8"))

    recorded, now = saved("all_measurements.json")[0]["lexical"], measure(texts, {})
    print(f"{'5,000 documents':<34}{'original':>10}{'copy':>10}")
    for name in ("ttr", "entropy_1gram", "entropy_3gram", "zipf_alpha"):
        print(f"{name:<34}{recorded[name]:>10.4f}{now[name]:>10.4f}")
    words = [t.split() for t in texts if len(t.split()) >= 5]
    pairs = {
        "distinct words per document": (saved("lexical_per_doc.json")["0"]["ttr_per_doc"],
                                        [len(set(w)) / len(w) for w in words]),
        "perplexity, 200 documents": (saved("all_measurements_v2.json")[0]["perplexity_inversion_fixed"]["ppl_g0_per_sample"],
                                      perplexities([texts[i] for i in chosen_for_ppl(len(texts))])),
    }
    for name, (original, copy) in pairs.items():
        test = stats.ks_2samp(original, copy)
        print(f"{name + ', median':<34}{np.median(original):>10.4f}{np.median(copy):>10.4f}"
              f"   Kolmogorov-Smirnov distance {test.statistic:.3f}, p={test.pvalue:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare the text with the saved statistics")
    if parser.parse_args().check:
        check([d["text"] for d in read_jsonl(G0_FILE)])
        return
    texts = generate([d["text"] for d in read_jsonl(CORPUS)])
    G0_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(G0_FILE, "w", encoding="utf-8", newline="\n") as f:
        for i, text in enumerate(texts):
            f.write(json.dumps({"id": f"G0_{i}", "text": text}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
