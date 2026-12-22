"""
Score Calibration Mixtures
=========================================
Applies the MCO measurement framework to each calibration mixture
and produces the ground-truth calibration curve.

Usage:
    python score_mixtures.py

Output:
    phase5_index/calibration/calibration_results.json
    phase5_index/calibration/calibration_curve.txt  (printable table)
"""

import json
import math
import time
from pathlib import Path

from scipy import stats

from phase5_index.run_dataset import (compute_composite, load_anchors, load_encoder, load_pack,
                                      measure_lexical, measure_ppl, measure_semantic)

CALIBRATION_DIR = Path("phase5_index/calibration")


def load_mixture(path):
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("text", "").strip():
                docs.append(d["text"])
    return docs


def main():
    anchors = load_anchors()
    pack = load_pack()
    encoder, device = load_encoder(pack)
    print(f"Encoder loaded. Device: {device}")

    # Find all mixture files
    mixture_files = sorted(CALIBRATION_DIR.glob("mixture_*pct_synthetic.jsonl"))
    if not mixture_files:
        print("No mixture files found. Run create_mixtures.py first.")
        return

    all_results = []
    for mpath in mixture_files:
        frac_pct = int(mpath.stem.split("_")[1].replace("pct", ""))
        frac = frac_pct / 100.0
        docs = load_mixture(mpath)
        print(f"\n[{frac_pct:3d}% synthetic] {len(docs)} docs")
        t = time.time()

        lex = measure_lexical(docs, pack)
        sem = measure_semantic(docs, pack, encoder)
        ppl = measure_ppl(docs, pack, device)
        composite, scores, _ = compute_composite(lex, sem, ppl, anchors)

        elapsed = round((time.time() - t) / 60, 1)
        print(f"  ttr={lex['ttr']:.4f}  kl={lex['kl_div_1gram']:.4f}  "
              f"ppl_ratio={ppl.get('ppl_ratio_vs_baseline', 'N/A')}  "
              f"composite={composite:.4f}  ({elapsed}min)")

        all_results.append({
            "true_synthetic_fraction": frac,
            "true_synthetic_pct": frac_pct,
            "n_docs": len(docs),
            "composite_index": composite,
            "component_scores": scores,
            "raw": {"lexical": lex, "semantic": sem,
                    "ppl": {k: v for k, v in ppl.items() if k != "ppl_per_sample"}},
            "elapsed_minutes": elapsed,
        })

    # Save results
    out_path = CALIBRATION_DIR / "calibration_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # Print calibration table
    print("\n" + "=" * 55)
    print("CALIBRATION CURVE — Composite Index vs True Synthetic Fraction")
    print("=" * 55)
    print(f"  {'True %':>7} | {'Composite':>10} | {'TTR':>7} | {'PPL ratio':>10}")
    print("-" * 55)
    for r in all_results:
        print(f"  {r['true_synthetic_pct']:>6}% | "
              f"{r['composite_index']:>10.4f} | "
              f"{r['raw']['lexical']['ttr']:>7.4f} | "
              f"{str(r['raw']['ppl'].get('ppl_ratio_vs_baseline', 'N/A')):>10}")

    # Test monotonicity
    composites = [r["composite_index"] for r in all_results]
    fractions  = [r["true_synthetic_fraction"] for r in all_results]
    # The usual p-value assumes a large sample; with five points, count the orderings instead.
    test = stats.permutation_test((composites,), lambda c: stats.spearmanr(fractions, c).statistic,
                                  permutation_type="pairings", n_resamples=math.factorial(len(composites)))
    corr, p = float(test.statistic), float(test.pvalue)
    print(f"\nSpearman correlation: rho={corr:.4f}  exact p={p:.4f}")
    if corr > 0.8 and p < 0.05:
        print("HYPOTHESIS SUPPORTED: composite index tracks synthetic fraction monotonically.")
    else:
        print("HYPOTHESIS NOT SUPPORTED: index is not monotonic with synthetic fraction.")
        print("Calibration needs adjustment before publishing contamination index.")

    # Save curve text for paper
    curve_path = CALIBRATION_DIR / "calibration_curve.txt"
    with open(curve_path, "w", encoding="utf-8") as f:
        f.write("True Synthetic %  |  Composite Index\n")
        for r in all_results:
            f.write(f"  {r['true_synthetic_pct']:>3}%  |  {r['composite_index']:.4f}\n")
        f.write(f"\nSpearman rho={corr:.4f}  exact p={p:.4f}\n")
    print(f"Curve written to {curve_path}")


if __name__ == "__main__":
    main()