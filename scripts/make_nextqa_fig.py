"""NExT-QA accuracy-vs-compute Pareto for the supplement.

Regenerated from eval/pareto.py's output for two reasons: that script plots every
policy present in the run, which put an undefined `hybrid` curve in the submitted
Figure 3, and it authored at 5.2in for a 3.25in column so the labels rendered tiny.
Here we plot only policies the paper defines, add the random baseline, and size the
figure for the width it is printed at.

Run: python scripts/make_nextqa_fig.py --out outputs/figs/nextqa_pareto.png
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RANDS = [f"random{i}" for i in range(5)]
STYLE = [("uniform",       "#1f77b4", "o", "--", "uniform"),
         ("random",        "#2ca02c", "s", "--", "random"),
         ("motion",        "#7f7f7f", "v", ":",  "motion$^\\dagger$"),
         ("diversity",     "#8c564b", "D", ":",  "diversity$^\\dagger$"),
         ("relevance",     "#d62728", "*", "-",  "GLANCE-rel"),
         ("relevance_div", "#9467bd", "P", "-",  "GLANCE-rel+div")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results/nextqa_main")
    ap.add_argument("--rand", default="results/nextqa_rand")
    ap.add_argument("--out", default="outputs/figs/nextqa_pareto.png")
    a = ap.parse_args()

    rows = []
    for d in (a.main, a.rand):
        for l in open(os.path.join(d, "records.jsonl")):
            r = json.loads(l); r["uid"] = f"{r['video_id']}:{r['qid']}"; rows.append(r)
    budgets = sorted({r["budget"] for r in rows if r["policy"] == "uniform"})
    pols = {r["policy"] for r in rows}

    def agg(p, K, key):
        v = [r[key] for r in rows if r["policy"] == p and r["budget"] == K]
        return float(np.mean(v)) if v else np.nan

    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 5.6,
                         "xtick.labelsize": 6.2, "ytick.labelsize": 6.2})
    fig, ax = plt.subplots(figsize=(3.32, 2.05))
    rp = sorted(pols & set(RANDS))
    for name, c, mk, ls, lab in STYLE:
        if name == "random":
            if not rp:
                continue
            xs = [np.mean([agg(p, K, "vision_tokens") for p in rp]) for K in budgets]
            ym = np.array([[agg(p, K, "correct") for K in budgets] for p in rp])
            ax.plot(xs, ym.mean(0), marker=mk, color=c, ls=ls, lw=1.3, ms=3, label=lab)
            ax.fill_between(xs, ym.min(0), ym.max(0), color=c, alpha=0.16, lw=0)
            continue
        if name not in pols:
            continue
        ax.plot([agg(name, K, "vision_tokens") for K in budgets],
                [agg(name, K, "correct") for K in budgets],
                marker=mk, color=c, ls=ls, lw=1.3, ms=3.4, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("mean vision tokens per question")
    ax.set_ylabel("accuracy")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", framealpha=0.9, ncol=2)
    plt.tight_layout(pad=0.25)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    plt.savefig(a.out, dpi=200)
    print("->", a.out, "| policies plotted:",
          [s[0] for s in STYLE if s[0] in pols or (s[0] == 'random' and rp)])


if __name__ == "__main__":
    main()
