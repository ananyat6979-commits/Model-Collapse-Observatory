import hashlib
import json
from pathlib import Path

import pytest

from phase3_measurements.layers.lexical import compute_kl_divergence
from phase5_index import run_dataset
from phase5_index.detection_limit import summary
from phase5_index.holdout import corpus_ids, unseen_documents
from phase5_index.measure_anchors import anchors_from, effect_r, split_generated
from phase5_index.run_dataset import compute_composite, first_tokens, measure_lexical

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def baseline():
    return json.loads((ROOT / "phase1_baseline/measurements/kl_baseline_distributions.json").read_text(encoding="utf-8"))


def mixture(percent):
    path = ROOT / f"phase5_index/calibration/mixture_{percent:03d}pct_synthetic.jsonl"
    return [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()]


def test_text_with_the_baseline_distribution_has_almost_no_divergence():
    words = {f"w{i}": i for i in range(1, 200)}
    text = " ".join(" ".join([w] * n) for w, n in words.items())
    total = sum(words.values())
    assert compute_kl_divergence([text], {w: n / total for w, n in words.items()}, total) < 0.01


def test_divergence_is_not_a_restatement_of_entropy(baseline):
    """With the old smoothing every baseline word got nearly the same probability, so KL + entropy was constant."""
    common = " ".join(list(baseline["unigram_distribution"])[:50])
    rare = " ".join(list(baseline["unigram_distribution"])[-50:])
    kl = [compute_kl_divergence([t], baseline["unigram_distribution"], baseline["unigram_total_tokens"]) for t in (common, rare)]
    assert kl[1] - kl[0] > 5


def test_divergence_grows_with_the_synthetic_share(baseline):
    kl = [compute_kl_divergence([" ".join(d) for d in first_tokens(mixture(p))],
                                baseline["unigram_distribution"], baseline["unigram_total_tokens"])
          for p in (0, 25, 50, 75, 100)]
    assert kl == sorted(kl) and kl[0] < 1.2 < 1.4 < kl[-1]


def test_every_sample_is_measured_on_the_same_number_of_tokens(baseline):
    docs = mixture(100)
    pack = {"kl_distributions": baseline}
    assert sum(map(len, first_tokens(docs))) == run_dataset.LEXICAL_TOKENS
    assert measure_lexical(docs, pack) == measure_lexical(docs + mixture(0), pack)
    with pytest.raises(ValueError, match="lexical signals need"):
        measure_lexical(docs[:10], pack)


ANCHORS = {
    "lexical_ttr": {"human": 0.2, "g3": 0.1, "effect_r": 0.6},
    "lexical_kl": {"human": 0.5, "g3": 1.5, "effect_r": 0.4},
    "ppl_predictability": {"human": 1.5, "g3": 8.5, "effect_r": 0.7},
}


@pytest.mark.parametrize(("ttr", "kl", "ppl", "expected"), [(0.2, 0.5, 1.5, 0.0), (0.1, 1.5, 8.5, 1.0), (0.15, 1.0, 5.0, 0.5)])
def test_the_index_runs_from_human_text_to_the_third_generation(ttr, kl, ppl, expected):
    composite, scores, weights = compute_composite(
        {"ttr": ttr, "kl_div_1gram": kl}, {"ppl_ratio_vs_baseline": ppl}, ANCHORS)
    assert composite == pytest.approx(expected) and set(scores) == set(weights)


def test_weights_are_the_measured_effect_sizes():
    lexical = [{"ttr": 0.2, "kl_div_1gram": 0.5}, {"ttr": 0.1, "kl_div_1gram": 1.5}]
    ppl = [{"ppl_ratio_vs_baseline": 1.5, "ppl_per_sample": [9, 8, 7]}, {"ppl_ratio_vs_baseline": 8.5, "ppl_per_sample": [3, 2, 1]}]
    anchors = anchors_from(lexical, ppl, [([3, 2, 1], [1, 2, 3]), ([3, 2, 1], [4, 5, 6])])
    assert anchors["lexical_ttr"]["effect_r"] == 0
    assert anchors["lexical_kl"]["effect_r"] == anchors["ppl_predictability"]["effect_r"] == effect_r([1, 2, 3], [4, 5, 6]) > 0.7


def test_missing_anchors_stop_the_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(run_dataset, "ANCHORS_FILE", tmp_path / "anchors.json")
    with pytest.raises(FileNotFoundError, match="measure_anchors"):
        run_dataset.load_anchors()


def test_the_three_uses_of_generated_text_share_no_document():
    parts = split_generated([{"text": str(i)} for i in range(5000)])
    assert [len(p) for p in parts] == [1000, 1000, 3000] and len(set().union(*parts)) == 5000


def test_a_share_is_noticed_when_it_leaves_the_range_of_human_text():
    human = [i / 100 for i in range(40)]
    rows = summary({0.0: human, 0.1: [i + 0.2 for i in human], 0.5: [i + 1 for i in human]})
    assert [r["noticed"] for r in rows] == [0.05, 0.55, 1.0]


def test_passages_start_with_a_paragraph_and_have_one_length():
    front, body = " ".join(["title"] * run_dataset.FRONT_MATTER), "\r\n\r\n".join(f"start{i} " + "word " * 99 for i in range(9))
    found = run_dataset.passages(front + "\n\n" + body)
    assert [p.split()[0] for p in found] == ["start0", "start2", "start4", "start6"]
    assert {len(p.split()) for p in found} == {run_dataset.PASSAGE_WORDS}


def article(number, words=60):
    return {"id": number, "text": " ".join(f"word{i}" for i in range(words))}


def test_held_out_documents_are_new_and_prepared_like_the_corpus():
    articles = [article(1), article(2, words=10), article(3, words=300), article(3), article(4)]
    docs = unseen_documents(articles, {"1"}, 2, max_tokens=135)
    assert [d["id"] for d in docs] == ["3", "4"]
    assert len(docs[0]["text"].split()) == 135
    with pytest.raises(RuntimeError, match="found 2"):
        unseen_documents(articles, {"1"}, 3, max_tokens=135)


def test_the_corpus_must_be_the_one_in_the_manifest(tmp_path):
    corpus, manifest = tmp_path / "documents.jsonl", tmp_path / "manifest.json"
    corpus.write_bytes(b'{"id": "7", "text": "x"}\n')
    manifest.write_text(json.dumps({"corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest()}))
    assert corpus_ids(corpus, manifest) == {"7"}
    corpus.write_bytes(b'{"id": "8", "text": "x"}\n')
    with pytest.raises(ValueError, match="is not the corpus"):
        corpus_ids(corpus, manifest)


def test_a_fresh_clone_computes_the_binary_files_it_lacks(tmp_path, monkeypatch):
    """The repository holds semantic_baseline.json, but not the two files that later stages read."""
    from phase1_baseline import embeddings, run
    from phase1_baseline.corpus import ingest
    computed = []
    monkeypatch.setattr(ingest, "load_corpus", lambda corpus_dir: ["text"])
    monkeypatch.setattr(embeddings, "compute_semantic_baseline", lambda docs, *args, **kwargs: computed.append(docs))
    measurements = tmp_path / "measurements"
    measurements.mkdir()
    (measurements / "semantic_baseline.json").write_text("{}")
    run.stage_semantic(tmp_path, "hash", 42, skip_existing=True)
    assert computed == [["text"]]
    for name in ("pca_transform.pkl", "semantic_embeddings_pca.npy"):
        (measurements / name).touch()
    run.stage_semantic(tmp_path, "hash", 42, skip_existing=True)
    assert len(computed) == 1
