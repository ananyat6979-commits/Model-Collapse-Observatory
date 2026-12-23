"""
Human Wikipedia documents the framework has never seen.

The 5,000 documents of the Phase 1 corpus define the baseline and trained the
simulated generations, so none of them can test the index. This script reads the
same Wikipedia snapshot with the same cleaning and length cap, skips every article
of the corpus, and writes four sets that share no article:

    phase5_index/holdout/mixtures.jsonl    human part of the calibration mixtures
    phase5_index/holdout/control.jsonl     the negative control
    phase5_index/holdout/anchors.jsonl     the human end of the index
    phase5_index/holdout/detection.jsonl   human part of the detection limit

The texts are not in the repository. manifest.json holds the hash of each set.

Usage:
    python phase5_index/holdout.py
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase1_baseline.corpus.ingest_hf import MIN_DOC_TOKENS, clean_hf_text, is_clean_utf8

CORPUS   = Path("phase1_baseline/corpus/documents.jsonl")
MANIFEST = Path("phase1_baseline/corpus/manifest.json")
OUT_DIR  = Path("phase5_index/holdout")
SEED     = 42
SIZES    = {"mixtures": 1000, "control": 1000, "anchors": 1000, "detection": 4000}


def corpus_ids(corpus=CORPUS, manifest=MANIFEST):
    """Article ids of the baseline corpus, after checking that this is that corpus."""
    data = corpus.read_bytes()
    expected = json.loads(manifest.read_text(encoding="utf-8"))["corpus_sha256"]
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{corpus} is not the corpus described in {manifest}")
    return {json.loads(line)["id"] for line in data.decode("utf-8").splitlines() if line}


def unseen_documents(articles, seen, n, max_tokens):
    """The first n usable articles that are not in `seen`, prepared like the corpus."""
    docs, taken = [], set(seen)
    for article in articles:
        article_id = str(article["id"])
        text = clean_hf_text(article["text"])
        tokens = text.split()
        if article_id in taken or len(tokens) < MIN_DOC_TOKENS or not is_clean_utf8(text):
            continue
        taken.add(article_id)
        docs.append({"id": article_id, "text": " ".join(tokens[:max_tokens]) if len(tokens) > max_tokens else text})
        if len(docs) == n:
            return docs
    raise RuntimeError(f"found {len(docs)} unseen documents, need {n}")


def main():
    from datasets import load_dataset
    seen = corpus_ids()
    max_tokens = json.loads(MANIFEST.read_text(encoding="utf-8"))["preprocessing"]["max_doc_tokens"]
    articles = load_dataset("parquet", split="train", streaming=True,
                            data_files="hf://datasets/legacy-datasets/wikipedia/data/20220301.en/*.parquet")
    docs = unseen_documents(articles.shuffle(seed=SEED, buffer_size=10_000), seen, sum(SIZES.values()), max_tokens)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start, hashes = 0, {}
    for name, size in SIZES.items():
        lines = "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs[start:start + size]).encode("utf-8")
        (OUT_DIR / f"{name}.jsonl").write_bytes(lines)
        hashes[name] = {"documents": size, "sha256": hashlib.sha256(lines).hexdigest()}
        start += size
        print(f"{size} documents -> {OUT_DIR / name}.jsonl")
    (OUT_DIR / "manifest.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
