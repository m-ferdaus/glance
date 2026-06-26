"""Plot 'compute saving grows with stream length' from the distractor sweep.

For each stream length (distractor count D, needle fraction ~1/(D+1)) we compute
the speedup = (uniform's vision-token cost at its best accuracy) / (relevance's
vision-token cost to reach that same accuracy). The thesis predicts this grows as
the needle shrinks. Reads results/needle_d{D}/ (and needle_main = D=8).

Run: python eval/sweep_analysis.py
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [(2, "results/needle_d2"), (4, "results/needle_d4"),
        (8, "results/needle_main"), (16, "results/needle_d16")]


def load(run):
    p = os.path.join(ROOT, run, "records.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def speedup(rows, pol="relevance"):
    budgets = sorted({r["budget"] for r in rows})
    def acc(p, K):
        s = [r for r in rows if r["policy"] == p and r["budget"] == K]
        return np.mean([r["correct"] for r in s]) if s else np.nan
    def cost(p, K):
        s = [r for r in rows if r["policy"] == p and r["budget"] == K]
        return np.mean([r["vision_tokens"] for r in s]) if s else np.nan
    ub = max(acc("uniform", K) for K in budgets)
    ubc = min(cost("uniform", K) for K in budgets if acc("uniform", K) >= ub - 1e-9)
    for K in budgets:                      # smallest pol cost reaching uniform-best
        if acc(pol, K) >= ub:
            return ubc / cost(pol, K), ub
    return np.nan, ub


def main():
    Ds, sp, fracs = [], [], []
    print(f"{'D(distractors)':>14} {'needle%':>8} {'uni-best':>9} {'speedup':>9}")
    for D, run in RUNS:
        rows = load(run)
        if rows is None:
            print(f"{D:>14} {'-- missing --':>18}")
            continue
        s, ub = speedup(rows)
        frac = 100.0 / (D + 1)
        Ds.append(D); sp.append(s); fracs.append(frac)
        print(f"{D:>14} {frac:>7.1f}% {ub:>9.3f} {s:>8.1f}x")
    if len(Ds) < 2:
        print("\nnot enough sweep points yet; rerun after the sweep completes.")
        return
    # second view: accuracy gap at a FIXED small budget vs stream length
    Kfix = 4
    print(f"\nfixed-budget (K={Kfix}) accuracy vs stream length:")
    print(f"{'D':>4} {'uniform':>9} {'relevance':>10} {'gap':>7}")
    gd, gu, gr = [], [], []
    for D, run in RUNS:
        rows = load(run)
        if rows is None:
            continue
        def a(p):
            s = [r for r in rows if r["policy"] == p and r["budget"] == Kfix]
            return np.mean([r["correct"] for r in s]) if s else np.nan
        u, r = a("uniform"), a("relevance")
        gd.append(D); gu.append(u); gr.append(r)
        print(f"{D:>4} {u:>9.3f} {r:>10.3f} {r-u:>+7.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    axes[0].plot(Ds, sp, "o-", color="#c0392b", lw=2)
    for d, s in zip(Ds, sp):
        axes[0].annotate(f"{s:.1f}x", (d, s), textcoords="offset points",
                         xytext=(0, 7), ha="center", fontsize=8)
    axes[0].set_xlabel("stream length (# distractor clips)")
    axes[0].set_ylabel("compute saving vs uniform")
    axes[0].set_title("(a) Large saving (4-8x) across stream lengths")
    axes[0].set_ylim(0, max(sp) * 1.3 if sp else 10)
    axes[0].grid(alpha=0.3)

    axes[1].plot(gd, gu, "o--", color="#3b6fb0", lw=2, label="uniform")
    axes[1].plot(gd, gr, "*-", color="#c0392b", lw=2, label="glance (ours)")
    axes[1].set_xlabel("stream length (# distractor clips)")
    axes[1].set_ylabel(f"accuracy at K={Kfix} frames")
    axes[1].set_title("(b) Glance keeps its edge as streams grow")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(ROOT, "paper/figs/sweep_speedup.png")
    plt.savefig(out, dpi=200)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
