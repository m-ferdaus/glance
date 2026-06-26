"""Simulate the confidence-threshold (tau) sweep for closed-loop active glancing
from the rollout traces, and compare its accuracy-vs-average-cost Pareto against
fixed-budget relevance and uniform. Active stops at the first glanced size whose
answer-margin >= tau (else the largest size). Cost = vision tokens of the final
(unique) frame set, since the vision encoder encodes each frame once.

Run: python eval/active_analysis.py results/active_nextqa [fig.png]
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(run):
    return [json.loads(l) for l in open(os.path.join(run, "traces.jsonl"))]


def active_point(traces, tau):
    """mean (accuracy, vision_tokens, n_frames) when stopping at first margin>=tau."""
    acc, cost, nf = [], [], []
    for t in traces:
        steps = t["active"]
        if not steps:
            continue
        stop = next((s for s in steps if s["margin"] >= tau), steps[-1])
        acc.append(stop["correct"]); cost.append(stop["vtok"]); nf.append(stop["size"])
    return np.mean(acc), np.mean(cost), np.mean(nf)


def fixed_curve(traces, key):
    """relevance/uniform accuracy and cost at each fixed size."""
    sizes = sorted({s["size"] for t in traces for s in t[key]})
    xs, ys = [], []
    for K in sizes:
        c = [s for t in traces for s in t[key] if s["size"] == K]
        ys.append(np.mean([s["correct"] for s in c]))
        xs.append(np.mean([s["vtok"] for s in c]))
    return np.array(xs), np.array(ys), sizes


def main(run, figpath=None):
    traces = load(run)
    n = len(traces)
    print(f"=== {run} ({n} questions) ===")

    # margin calibration: does higher margin => more likely correct?
    pairs = [(s["margin"], s["correct"]) for t in traces for s in t["active"]]
    m = np.array([p[0] for p in pairs]); c = np.array([p[1] for p in pairs])
    for lo, hi in [(0, .2), (.2, .5), (.5, .8), (.8, 1.01)]:
        msk = (m >= lo) & (m < hi)
        if msk.sum():
            print(f"  margin[{lo:.1f},{hi:.1f}): acc={c[msk].mean():.3f}  n={msk.sum()}")

    rx, ry, _ = fixed_curve(traces, "active")     # relevance-order fixed = the trace itself
    ux, uy, _ = fixed_curve(traces, "uniform")
    print(f"\nfixed relevance best acc={ry.max():.3f}; uniform best acc={uy.max():.3f}")

    taus = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99]
    ax_, ay_, an_ = [], [], []
    print("\nactive glancing (tau sweep):")
    print(f"  {'tau':>5}{'acc':>8}{'avg-vtok':>10}{'avg-frames':>11}")
    for tau in taus:
        acc, cost, nf = active_point(traces, tau)
        ax_.append(cost); ay_.append(acc); an_.append(nf)
        print(f"  {tau:>5.2f}{acc:>8.3f}{cost:>10.0f}{nf:>11.1f}")

    # headline: active accuracy at the avg-cost matched to uniform's best
    ub = uy.max(); ubc = ux[np.argmax(uy)]
    # active point reaching uniform-best accuracy at lowest cost
    reach = [(c, ac, nf) for c, ac, nf in zip(ax_, ay_, an_) if ac >= ub]
    if reach:
        c, ac, nf = min(reach, key=lambda z: z[0])
        print(f"\nactive reaches uniform-best ({ub:.3f}) at avg {c:.0f} vtok "
              f"({nf:.1f} frames) vs uniform {ubc:.0f} -> {ubc/c:.1f}x cheaper on average")

    plt.figure(figsize=(5.0, 3.8))
    plt.plot(ux, uy, "o--", color="#3b6fb0", lw=2, label="uniform (fixed)")
    plt.plot(rx, ry, "s-", color="#8e44ad", lw=2, label="relevance (fixed)")
    plt.plot(ax_, ay_, "*-", color="#c0392b", lw=2.4, label="active (ours)")
    plt.xlabel("mean vision tokens per question")
    plt.ylabel("accuracy")
    plt.title(f"Closed-loop active glancing ({n} Q)")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    out = figpath or os.path.join(run, "active_pareto.png")
    plt.savefig(out, dpi=200); print(f"saved {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
