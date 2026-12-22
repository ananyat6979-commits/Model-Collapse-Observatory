"""
MCO Phase 5: Real Dataset Contamination Index
===============================================
Scores multiple real training datasets using the MCO measurement framework.

Datasets:
  1. Wikipedia held-out (negative control, known human, not in the baseline corpus)
  2. C4 validation split (web-crawled, contamination unknown)
  3. The Pile Common Crawl subset (contamination unknown)
  4. TinyStories (known synthetic)

Usage:
    python phase5_index/measure_anchors.py                      # once, before scoring
    python phase5_index/run_dataset.py --dataset wikipedia_holdout

Requires: datasets, sentence-transformers, torch, scipy
"""

import argparse
import json
import math
import pickle
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase3_measurements.layers.lexical import compute_kl_divergence


# ── Configuration ─────────────────────────────────────────────────────────────

REFERENCE_PACK   = Path("phase1_baseline/reference_pack.pkl")
HOLDOUT_FILE     = Path("phase5_index/holdout/control.jsonl")
ANCHORS_FILE     = Path("phase5_index/anchors.json")
OUTPUT_DIR       = Path("phase5_index/results")

SEED      = 42
N_SAMPLES = 1000   # documents per dataset
PPL_SAMPLES = 200  # PPL subsample
# TTR falls and KL changes as a sample grows, so every sample is cut to the same token count.
LEXICAL_TOKENS = 75_000

SEMANTIC_WEIGHT = 0.300  # a judgement, not a measurement: the signal is weak at this scale
# Tail mass is excluded: domain mismatch makes it unreliable for real datasets.


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ── Dataset loaders ───────────────────────────────────────────────────────────

def load_wikipedia_holdout(n=N_SAMPLES):
    """
    The NEGATIVE CONTROL: human Wikipedia documents that are not in the baseline
    corpus and not in the calibration mixtures. Written by phase5_index/holdout.py.
    """
    docs = [d["text"] for d in read_jsonl(HOLDOUT_FILE)][:n]
    print(f"  Wikipedia holdout: {len(docs)} docs")
    return docs, {
        "dataset_name": "Wikipedia, outside the baseline corpus",
        "ground_truth": "known human, negative control",
    }


def load_c4(n=N_SAMPLES, seed=SEED):
    """
    C4 validation split: web-crawled, filtered Common Crawl.
    """
    from datasets import load_dataset
    print("  Loading C4 validation split (streaming)...")
    ds = load_dataset("json", split="train", streaming=True,
                      data_files="hf://datasets/allenai/c4/en/c4-validation.*.json.gz")
    ds = ds.shuffle(seed=seed, buffer_size=10000)
    docs = []
    for item in ds:
        text = item.get("text", "")
        if text and len(text.split()) >= 30:
            docs.append(text[:2000].strip())  # cap length
        if len(docs) >= n:
            break
    print(f"  C4: {len(docs)} docs loaded")
    print(f"  Sample: {docs[0][:120]}...")
    return docs, {
        "dataset_name": "allenai/c4",
        "dataset_version": "en",
        "dataset_source_url": "https://huggingface.co/datasets/allenai/c4",
        "ground_truth": "unknown, web crawl with quality filtering",
    }


def load_pile_cc(n=N_SAMPLES, seed=SEED):
    """
    The Pile: Common Crawl subset (Pile-CC), read from the copy without the
    copyrighted parts, because the original is no longer distributed.
    """
    from datasets import load_dataset
    print("  Loading The Pile Common Crawl subset (streaming)...")
    ds = load_dataset("monology/pile-uncopyrighted", split="train", streaming=True)
    ds = ds.filter(lambda x: x["meta"].get("pile_set_name") == "Pile-CC")
    ds = ds.shuffle(seed=seed, buffer_size=10000)
    docs = []
    for item in ds:
        text = item.get("text", "")
        if text and len(text.split()) >= 30:
            docs.append(text[:2000].strip())
        if len(docs) >= n:
            break
    print(f"  Pile-CC: {len(docs)} docs loaded")
    print(f"  Sample: {docs[0][:120]}...")
    return docs, {
        "dataset_name": "monology/pile-uncopyrighted (Pile-CC)",
        "dataset_source_url": "https://huggingface.co/datasets/monology/pile-uncopyrighted",
        "ground_truth": "unknown, internet crawl",
    }


def load_tinystories(n=N_SAMPLES, seed=SEED):
    """TinyStories: children's stories written by GPT-3.5 and GPT-4."""
    from datasets import load_dataset
    print("  Loading TinyStories (streaming)...")
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10000)
    docs = []
    for item in ds:
        text = item["text"].strip()
        if len(text.split()) >= 30:
            docs.append(text[:2000])
        if len(docs) >= n:
            break
    print(f"  TinyStories: {len(docs)} docs loaded")
    return docs, {
        "dataset_name": "roneneldan/TinyStories",
        "dataset_source_url": "https://huggingface.co/datasets/roneneldan/TinyStories",
        "ground_truth": "100% synthetic (GPT-3.5 and GPT-4)",
    }


LOADERS = {
    "wikipedia_holdout": load_wikipedia_holdout,
    "c4":                load_c4,
    "pile_cc":           load_pile_cc,
    "tinystories":       load_tinystories,
}


# ── Measurement functions ─────────────────────────────────────────────────────

def first_tokens(docs, limit=LEXICAL_TOKENS):
    """The first `limit` whitespace tokens of the documents, still split by document."""
    kept, left = [], limit
    for doc in docs:
        kept.append(doc.split()[:left])
        left -= len(kept[-1])
        if left == 0:
            return kept
    raise ValueError(f"the sample has {limit - left:,} tokens, and lexical signals need {limit:,}")


def measure_lexical(docs, pack):
    kl_dists = pack["kl_distributions"]
    uni_base = kl_dists["unigram_distribution"]

    tokenized = first_tokens(docs)
    all_tokens = [t for toks in tokenized for t in toks]
    vocab = Counter(all_tokens)
    total = len(all_tokens)
    ttr = len(vocab) / total if total else 0

    def ngram_entropy(n):
        counts = Counter()
        for toks in tokenized:
            for i in range(len(toks)-n+1):
                counts[tuple(toks[i:i+n])] += 1
        s = sum(counts.values())
        return -sum((c/s)*math.log2(c/s) for c in counts.values()) if s else 0

    kl = compute_kl_divergence([" ".join(toks) for toks in tokenized], uni_base,
                               kl_dists["unigram_total_tokens"], kl_dists["laplace_alpha"])

    lex_b = pack.get("lexical", {})
    be = lex_b.get("entropy_1gram", None)
    e1g = ngram_entropy(1)

    return {
        "ttr": round(ttr, 6),
        "entropy_1gram": round(e1g, 6),
        "kl_div_1gram": round(kl, 6),
        "baseline_entropy_1gram": be,
        "entropy_rel_change": round((e1g-be)/be, 6) if be else None,
    }


def measure_semantic(docs, pack, encoder):
    from sklearn.neighbors import NearestNeighbors

    pca = pack["pca"]
    baseline_pca = pack["embeddings_pca"]
    sem_b = pack.get("semantic", {})

    gen_emb = encoder.encode(
        docs, batch_size=32, show_progress_bar=True, convert_to_numpy=True
    ).astype(np.float32)
    gen_pca = pca.transform(gen_emb)

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(gen_emb), size=min(500, len(gen_emb)), replace=False)
    sub = gen_emb[idx]
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    norms = np.where(norms==0, 1, norms)
    normed = sub / norms
    sim = normed @ normed.T
    upper = np.triu_indices(len(normed), k=1)
    cos_dist = float(np.mean(1 - sim[upper]))

    # NN coverage (Fix 3, scale-robust)
    nbrs = NearestNeighbors(n_neighbors=2).fit(baseline_pca)
    baseline_self_dists, _ = nbrs.kneighbors(baseline_pca)
    threshold = float(np.percentile(baseline_self_dists[:, 1], 90))
    gen_dists, _ = nbrs.kneighbors(gen_pca)
    coverage = float(np.mean(gen_dists[:, 0] <= threshold))

    bc = sem_b.get("avg_pairwise_cosine_distance",
         sem_b.get("avg_cosine_distance", None))

    return {
        "avg_pairwise_cosine_dist": round(cos_dist, 6),
        "semantic_coverage": round(coverage, 6),
        "baseline_avg_cosine_dist": bc,
    }


def measure_ppl(docs, pack, device="cpu"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rng = np.random.default_rng(SEED)
    samples = [docs[i] for i in sorted(
        rng.choice(len(docs), size=min(PPL_SAMPLES, len(docs)), replace=False).tolist())]

    tok = AutoTokenizer.from_pretrained("distilgpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    g0 = AutoModelForCausalLM.from_pretrained("distilgpt2").to(device)
    g0.eval()
    for p in g0.parameters(): p.requires_grad = False

    ppls = []
    with torch.no_grad():
        for text in samples:
            enc = tok(text[:1024], return_tensors="pt", truncation=True,
                      max_length=128).to(device)
            if enc.input_ids.size(1) < 2: continue
            out = g0(**enc, labels=enc.input_ids.clone())
            ppl = math.exp(out.loss.item())
            if math.isfinite(ppl) and ppl < 10000:
                ppls.append(ppl)

    del g0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ppl_baseline = pack.get("ppl_baseline", {}).get("mean_ppl", 44.44)
    mean_ppl = float(np.mean(ppls)) if ppls else float("nan")
    ppl_ratio = ppl_baseline / mean_ppl if mean_ppl > 0 else None

    return {
        "mean_ppl_under_g0": round(mean_ppl, 4),
        "std_ppl_under_g0": round(float(np.std(ppls)), 4) if ppls else None,
        "baseline_mean_ppl": ppl_baseline,
        "ppl_ratio_vs_baseline": round(ppl_ratio, 6) if ppl_ratio else None,
        "n_samples": len(ppls),
        "ppl_per_sample": [round(p, 4) for p in ppls],
    }


# ── Composite index ───────────────────────────────────────────────────────────

def load_anchors():
    if not ANCHORS_FILE.exists():
        raise FileNotFoundError(f"{ANCHORS_FILE} is missing: run python phase5_index/measure_anchors.py first")
    with open(ANCHORS_FILE, encoding="utf-8") as f:
        return json.load(f)


def compute_composite(lex, sem, ppl_result, anchors):
    """
    Weighted composite contamination index.

    Each signal is placed between its value on G0 text (0, clean generated text) and on
    G3 text (1, collapsed text). The anchors were measured with the same functions,
    sample size and units as the datasets. The weights are the G0 against G3 effect sizes.
    """
    values = {
        "lexical_ttr": lex["ttr"],
        "lexical_kl": lex["kl_div_1gram"],
        "ppl_predictability": ppl_result["ppl_ratio_vs_baseline"],
    }
    weights = {**{k: anchors[k]["effect_r"] for k in values}, "semantic_coverage": SEMANTIC_WEIGHT}
    scores = {}
    for signal, value in values.items():
        g0, g3 = anchors[signal]["g0"], anchors[signal]["g3"]
        scores[signal] = max(0.0, min(1.0, (value - g0) / (g3 - g0)))
    # Inverted: high coverage (diverse) gives a low contamination score
    scores["semantic_coverage"] = max(0.0, min(1.0, 1.0 - sem["semantic_coverage"]))

    composite = sum(weights[k] * scores[k] for k in scores) / sum(weights.values())
    return round(composite, 4), {k: round(v, 4) for k, v in scores.items()}, weights


# ── Main ──────────────────────────────────────────────────────────────────────

def load_pack():
    """The Phase 1 reference pack and the measurements stored next to it."""
    with open(REFERENCE_PACK, "rb") as f:
        pack = pickle.load(f)
    for name, key in [
        ("lexical_baseline",          "lexical"),
        ("semantic_baseline",         "semantic"),
        ("ppl_baseline",              "ppl_baseline"),
        ("kl_baseline_distributions", "kl_distributions"),
    ]:
        with open(f"phase1_baseline/measurements/{name}.json", encoding="utf-8") as f:
            pack[key] = json.load(f)
    return pack


def load_encoder(pack):
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer(pack["encoder_id"])
    encoder.eval()
    for p in encoder.parameters(): p.requires_grad = False
    return encoder, device


def run(dataset_name: str):
    print("=" * 60)
    print(f"MCO Phase 5 — {dataset_name}")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    anchors = load_anchors()
    pack = load_pack()
    encoder, device = load_encoder(pack)

    # Load dataset
    docs, metadata = LOADERS[dataset_name]()

    # Measure
    t0 = time.time()

    print("\n[1/3] Lexical...")
    lex = measure_lexical(docs, pack)
    print(f"  ttr={lex['ttr']:.4f}  entropy={lex['entropy_1gram']:.4f}  kl={lex['kl_div_1gram']:.4f}")

    print("\n[2/3] Semantic...")
    sem = measure_semantic(docs, pack, encoder)
    print(f"  cos_dist={sem['avg_pairwise_cosine_dist']:.4f}  coverage={sem['semantic_coverage']:.4f}")

    print("\n[3/3] PPL under G0...")
    ppl = measure_ppl(docs, pack, device=device)
    print(f"  mean_ppl={ppl['mean_ppl_under_g0']:.2f}  ratio={ppl['ppl_ratio_vs_baseline']:.4f}")

    elapsed = round((time.time() - t0) / 60, 1)

    # Composite
    composite, component_scores, weights = compute_composite(lex, sem, ppl, anchors)

    # Build index entry
    entry = {
        **metadata,
        "sample_size": len(docs),
        "sample_strategy": f"random streaming, seed={SEED}",
        "measurement_date": datetime.now().strftime("%Y-%m-%d"),
        "encoder_id": pack.get("encoder_id"),
        "reference_model": "distilgpt2 (82M, pretrained)",
        "elapsed_minutes": elapsed,
        "scores": {
            "ttr":                  lex["ttr"],
            "entropy_1gram":        lex["entropy_1gram"],
            "kl_div_1gram":         lex["kl_div_1gram"],
            "avg_pairwise_cos_dist":sem["avg_pairwise_cosine_dist"],
            "semantic_coverage":    sem["semantic_coverage"],
            "mean_ppl_under_g0":    ppl["mean_ppl_under_g0"],
            "ppl_ratio_vs_baseline":ppl["ppl_ratio_vs_baseline"],
            "composite_contamination_index": composite,
        },
        "component_scores": component_scores,
        "signal_weights_used": weights,
        "calibration_anchors": anchors,
        "caveats": [
            "Calibrated against DistilGPT-2 (82M) simulations, R=0.5",
            f"Lexical signals use the first {LEXICAL_TOKENS:,} tokens of every sample",
            "Reference encoder: all-MiniLM-L6-v2. Results not comparable across encoder choices",
            "Tail mass excluded from composite index — domain-dependent signal",
            "Semantic coverage: unreliable for diverse synthetic datasets (low weight applied)",
            "PPL ratio assumes G0=distilgpt2. Different reference models will give different scores",
            f"Sample size: {N_SAMPLES} documents — pilot scale only",
            "'Composite index' is not equivalent to 'fraction of synthetic documents'",
        ],
        "full_measurements": {"lexical": lex, "semantic": sem, "ppl": ppl},
    }

    # Save
    out_file = OUTPUT_DIR / f"{dataset_name}_index.json"
    with open(out_file, "w") as f:
        json.dump(entry, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"RESULTS — {metadata['dataset_name']}")
    print(f"{'='*60}")
    print(f"  Ground truth:  {metadata.get('ground_truth', 'unknown')}")
    print()
    print(f"  COMPOSITE INDEX: {composite:.4f} / 1.0")
    print()
    for sig, score in component_scores.items():
        w = weights[sig]
        bar = "█" * int(score * 20)
        print(f"  {sig:<25} {score:.4f}  (weight={w:.3f})  |{bar:<20}|")
    print()
    print(f"  Raw values (G0 and G3 are the anchors):")
    for name, signal, value in [("TTR", "lexical_ttr", lex["ttr"]), ("KL div", "lexical_kl", lex["kl_div_1gram"]),
                                ("PPL ratio", "ppl_predictability", ppl["ppl_ratio_vs_baseline"])]:
        print(f"    {name:<13}{value:.4f}  (G0: {anchors[signal]['g0']:.4f}, G3: {anchors[signal]['g3']:.4f})")
    print(f"    Semantic cov {sem['semantic_coverage']:.4f}")
    print()
    print(f"  Written to: {out_file}")
    print(f"  Runtime: {elapsed} min")

    # Validation note for negative control
    if dataset_name == "wikipedia_holdout":
        if composite < 0.25:
            print(f"\n  ✓ NEGATIVE CONTROL PASSED: composite={composite:.4f} < 0.25")
            print("  Framework correctly scores known-human text as low-contamination.")
        else:
            print(f"\n  ✗ NEGATIVE CONTROL FAILED: composite={composite:.4f} >= 0.25")
            print("  Framework over-flags human text. Calibration needs adjustment.")
            print("  Do not publish contamination index until this is resolved.")

    return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=list(LOADERS))
    args = parser.parse_args()
    run(args.dataset)
