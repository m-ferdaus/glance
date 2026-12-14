"""Two-panel needle figure for the revision.

(a) accuracy vs vision compute, with BOTH content-agnostic baselines (uniform grid
    and random draw, the latter as a mean over independent draws with a band) and
    the causal single-pass variant.
(b) needle-recall vs budget against the ANALYTIC chance line K/T. Any policy that
    cannot see where the needle is recalls it at exactly K/T in expectation, so
    this panel is the honest way to read the localization claim: uniform and
    random lie on the chance line, and only question-conditioned glancing leaves it.

Run: python scripts/make_needle_fig.py --run results/needle_rand \
        --out outputs/figs/needle_pareto.png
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

STYLE = {
    "uniform":          dict(c="#1f77b4", m="o", ls="--", lab="uniform (grid)"),
    "random":           dict(c="#2ca02c", m="s", ls="--", lab="random"),
    "relevance":        dict(c="#d62728", m="*", ls="-",  lab=r"\textsc{Glance}-rel"),
    "relevance_causal": dict(c="#ff7f0e", m="^", ls="-",  lab=r"\textsc{Glance}-causal"),
    "relevance_div":    dict(c="#9467bd", m="P", ls="-",  lab=r"\textsc{Glance}-rel+div"),
}
RANDS = [f"random{i}" for i in range(5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/needle_rand")
    ap.add_argument("--out", default="outputs/figs/needle_pareto.png")
    ap.add_argument("--cost", default="total", choices=["tokens", "total"],
                    help="x-axis for panel (a). 'tokens' = vision tokens sent to the "
                         "VLM, which is the term selection reduces and therefore "
                         "flatters it; 'total' = MEASURED end-to-end ms, i.e. frame "
                         "decode + CLIP front-end + VLM, which is what a deployment "
                         "pays. Constants from results/decode_cost (idle A100).")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.join(a.run, "records.jsonl"))]
    for r in rows:
        r["uid"] = f"{r['video_id']}:{r['qid']}"
    budgets = sorted({r["budget"] for r in rows})
    pols = sorted({r["policy"] for r in rows})
    rands = [p for p in pols if p in RANDS]

    def agg(pol, K, key):
        v = [r[key] for r in rows if r["policy"] == pol and r["budget"] == K]
        return float(np.mean(v)) if v else np.nan

    chance = {K: float(np.mean([K / r["pool_T"] for r in rows if r["budget"] == K]))
              for K in budgets}
    show = ["uniform", "relevance", "relevance_causal"]
    show = [p for p in show if p in pols]

    # sized for the single-column width it is printed at, so the labels render
    # at their nominal point size rather than being shrunk by \includegraphics
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 5.8,
                         "xtick.labelsize": 6.2, "ytick.labelsize": 6.2})
    fig, axes = plt.subplots(1, 2, figsize=(3.32, 1.72))

    # measured cost constants (results/decode_cost, idle A100). Selection must
    # decode and embed the whole pool; uniform/random decode only their K frames.
    DEC_SEL, FE_SEL = 2035.0, 364.0
    DEC_UNI = {1: 27., 2: 54., 4: 107., 8: 214., 16: 270., 32: 333.}
    VLM = {1: 60., 2: 64., 4: 81., 8: 129., 16: 233., 32: 441.}

    def cost(pol, K):
        if a.cost == "tokens":
            return agg(pol, K, "vision_tokens")
        sel = pol not in ("uniform", "uniform_mid") and not pol.startswith("random")
        return (DEC_SEL + FE_SEL if sel else DEC_UNI.get(K, 0.)) + VLM.get(K, 0.)

    # ---- (a) accuracy vs cost ----
    ax = axes[0]
    for pol in show:
        st = STYLE[pol]
        xs = [cost(pol, K) for K in budgets]
        ys = [agg(pol, K, "correct") for K in budgets]
        ax.plot(xs, ys, marker=st["m"], color=st["c"], ls=st["ls"], lw=1.3,
                ms=3.4, label=st["lab"].replace(r"\textsc{Glance}", "GLANCE"))
    if rands:
        xs = [np.mean([cost(p, K) for p in rands]) for K in budgets]
        ym = np.array([[agg(p, K, "correct") for K in budgets] for p in rands])
        st = STYLE["random"]
        ax.plot(xs, ym.mean(0), marker=st["m"], color=st["c"], ls=st["ls"], lw=1.3,
                ms=3, label="random")
        ax.fill_between(xs, ym.min(0), ym.max(0), color=st["c"], alpha=0.18, lw=0)
    ax.set_xscale("log")
    ax.set_xlabel("mean vision tokens" if a.cost == "tokens" else "end-to-end ms (decode+CLIP+VLM)")
    ax.set_ylabel("accuracy")
    ax.set_title("(a) accuracy vs " + ("vision compute" if a.cost=="tokens" else "measured total cost"), fontsize=7)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", framealpha=0.9)

    # ---- (b) needle-recall vs the analytic chance line ----
    ax = axes[1]
    ax.plot(budgets, [chance[K] for K in budgets], color="0.35", ls=":", lw=1.5,
            marker="", label="chance $K/T$")
    for pol in show:
        st = STYLE[pol]
        ys = [agg(pol, K, "needle_recall") for K in budgets]
        ax.plot(budgets, ys, marker=st["m"], color=st["c"], ls=st["ls"], lw=1.3,
                ms=3.4, label=st["lab"].replace(r"\textsc{Glance}", "GLANCE"))
    if rands:
        ym = np.array([[agg(p, K, "needle_recall") for K in budgets] for p in rands])
        st = STYLE["random"]
        ax.plot(budgets, ym.mean(0), marker=st["m"], color=st["c"], ls=st["ls"],
                lw=1.3, ms=3, label="random")
        ax.fill_between(budgets, ym.min(0), ym.max(0), color=st["c"], alpha=0.18, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(K) for K in budgets])
    ax.set_xlabel("frame budget $K$")
    ax.set_ylabel("needle-recall")
    ax.set_title("(b) needle-recall vs chance", fontsize=7)
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", framealpha=0.9)

    plt.tight_layout(pad=0.25, w_pad=0.6)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    plt.savefig(a.out, dpi=200)
    print(f"-> {a.out}")

    # numbers used in the caption / text
    print("\nchance K/T:", {K: round(chance[K], 4) for K in budgets})
    for pol in pols:
        print(f"{pol:<18}", {K: round(agg(pol, K, 'needle_recall') / chance[K], 2)
                             for K in budgets}, "(x chance)")


if __name__ == "__main__":
    main()
