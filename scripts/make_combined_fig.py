"""One compact two-panel figure replacing the separate active-glancing and
efficiency Pareto plots, so the revision's added material fits the same page
budget without dropping either result.

(a) closed-loop active glancing vs the fixed-budget policies (NExT-QA)
(b) frame selection vs FastV token pruning on a unified FLOPs axis (Video-MME)

Run: python scripts/make_combined_fig.py --active results/active_nextqa \
        --eff results/eff_vmme_full --out outputs/figs/active_efficiency.png
"""
from __future__ import annotations

import os
import sys
import json
import argparse
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.flops import total_tflops
from eval.active_analysis import load as load_traces, active_point, fixed_curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--active", default="results/active_nextqa")
    ap.add_argument("--eff", default="results/eff_vmme_full")
    ap.add_argument("--out", default="outputs/figs/active_efficiency.png")
    a = ap.parse_args()

    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 5.2,
                         "xtick.labelsize": 6.2, "ytick.labelsize": 6.2})
    fig, axes = plt.subplots(1, 2, figsize=(3.32, 1.62))

    # ---------- (a) active glancing ----------
    tr = load_traces(a.active)
    n = len(tr)
    rx, ry, _ = fixed_curve(tr, "active")
    ux, uy, _ = fixed_curve(tr, "uniform")
    ax_, ay_ = [], []
    for t in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99]:
        acc, cost, _ = active_point(tr, t)
        ax_.append(cost)
        ay_.append(acc)
    ax = axes[0]
    ax.plot(ux, uy, "o--", color="#3b6fb0", lw=1.2, ms=2.8, label="uniform (fixed)")
    ax.plot(rx, ry, "s-", color="#8e44ad", lw=1.2, ms=2.8, label="GLANCE (fixed)")
    ax.plot(ax_, ay_, "*-", color="#c0392b", lw=1.5, ms=4, label="active (ours)")
    ax.set_xscale("log")
    ax.set_xlabel("mean vision tokens")
    ax.set_ylabel("accuracy")
    ax.set_title("(a) active glancing, NExT-QA (%d Q)" % n, fontsize=6.6)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", framealpha=0.9)

    # ---------- (b) selection vs pruning on a unified FLOPs axis ----------
    rows = [json.loads(l) for l in open(os.path.join(a.eff, "records.jsonl"))]
    nq = len({(r["video_id"], r["qid"]) for r in rows})
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["K"], round(r["keep_ratio"], 2), r.get("prune_layer"))].append(r)
    pts = defaultdict(list)
    for (method, K, kr, pl), rs in sorted(groups.items()):
        acc = float(np.mean([r["correct"] for r in rs]))
        fl = float(np.mean([total_tflops(r["vis_tokens"], r["seq_full"],
                                         pl if method in ("fastv", "compose") else None, kr)
                            for r in rs]))
        pts[method].append((fl, acc))
    ax = axes[1]
    style = {"uniform": ("o--", "#3b6fb0", "uniform (frames)"),
             "fastv": ("^:", "#e08e0b", "FastV (prune)"),
             "relevance": ("s-", "#c0392b", "GLANCE"),
             "compose": ("D-", "#2ca02c", "GLANCE+FastV")}
    for method in ["uniform", "fastv", "relevance", "compose"]:
        if method not in pts:
            continue
        p = sorted(pts[method])
        m, c, lbl = style[method]
        ax.plot([z[0] for z in p], [z[1] for z in p], m, color=c, lw=1.2, ms=2.8, label=lbl)
    ax.set_xlabel("TFLOPs per question")
    ax.set_ylabel("accuracy")
    ax.set_title("(b) selection vs pruning, VMME (%d Q)" % nq, fontsize=6.6)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", framealpha=0.9)

    plt.tight_layout(pad=0.25, w_pad=0.6)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    plt.savefig(a.out, dpi=200)
    print("-> %s" % a.out)


if __name__ == "__main__":
    main()
