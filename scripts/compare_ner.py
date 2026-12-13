"""Collect outputs/*.json into one comparison table (mean ± std over seeds) and a learning-curve plot.

    python scripts/compare_ner.py outputs/baselines.json outputs/bilstm_crf.json outputs/berturk.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ORDER = ["Rules", "CRF", "BiLSTM-CRF", "BERTurk", "BioBERTurk"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="outputs/comparison")
    args = ap.parse_args()

    runs = [r for p in args.results for r in json.loads(Path(p).read_text(encoding="utf-8"))]
    groups = defaultdict(list)
    for r in runs:
        groups[(r["model"], r["train_frac"])].append(r)
    models = sorted({m for m, _ in groups}, key=lambda m: ORDER.index(m) if m in ORDER else 99)
    types = sorted({t for r in runs for t in r["per_type_f1"]})

    lines = ["| Model | Train docs | Seeds | P | R | F1 (mean ± std) | " + " | ".join(types) + " |",
             "|---" * (6 + len(types)) + "|"]
    for m in models:
        fracs = [f for mm, f in groups if mm == m]
        f = max(fracs)
        rs = groups[(m, f)]
        f1 = np.array([r["f1"] for r in rs])
        per = [np.mean([r["per_type_f1"].get(t, 0.0) for r in rs]) for t in types]
        lines.append(f"| {m} | {rs[0]['train_docs']} | {len(rs)} | {np.mean([r['precision'] for r in rs]):.3f} | "
                     f"{np.mean([r['recall'] for r in rs]):.3f} | {f1.mean():.3f} ± {f1.std():.3f} | "
                     + " | ".join(f"{x:.2f}" for x in per) + " |")
    table = "\n".join(lines)
    print(table)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".md").write_text(table + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in models:
        pts = sorted((f, [r for r in groups[(m, f)]]) for mm, f in groups if mm == m and f > 0)
        if len(pts) < 2:
            continue
        xs = [rs[0]["train_docs"] for _, rs in pts]
        ys = [np.mean([r["f1"] for r in rs]) for _, rs in pts]
        es = [np.std([r["f1"] for r in rs]) for _, rs in pts]
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=m)
    ax.set_xlabel("Training documents")
    ax.set_ylabel("Entity-level F1 (test)")
    ax.set_title("MedCase-TR NER learning curve")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out + "_learning_curve.png", dpi=150)
    print(f"saved {args.out}.md and {args.out}_learning_curve.png")


if __name__ == "__main__":
    main()
