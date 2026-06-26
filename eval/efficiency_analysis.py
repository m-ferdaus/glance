"""Unified accuracy-vs-FLOPs Pareto from the bake-off records. Computes total
TFLOPs (vision + LLM, FastV-aware) for every (method, K, keep_ratio) and plots:
frame selection (uniform, relevance) vs FastV token pruning vs the selection-pruning
composition. The claim is that frame selection dominates token pruning because it
also saves the vision encoder, and the composition pushes the frontier furthest.

Run: python eval/efficiency_analysis.py results/eff_vmme [fig.png]
"""
import os, sys, json
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.flops import total_tflops


def main(run, figpath=None):
    rows = [json.loads(l) for l in open(os.path.join(run, "records.jsonl"))]
    nq = len({(r["video_id"], r["qid"]) for r in rows})
    # group by operating point
    groups = defaultdict(list)
    for r in rows:
        key = (r["method"], r["K"], round(r["keep_ratio"], 2), r.get("prune_layer"))
        groups[key].append(r)

    pts = defaultdict(list)   # method -> list of (tflops, acc, label)
    print(f"=== {run} ({nq} questions) ===")
    print(f"{'method':10}{'K':>4}{'keep':>6}{'acc':>8}{'TFLOPs':>9}")
    for (method, K, kr, pl), rs in sorted(groups.items()):
        acc = np.mean([r["correct"] for r in rs])
        fl = np.mean([total_tflops(r["vis_tokens"], r["seq_full"],
                                   pl if method in ("fastv", "compose") else None, kr)
                      for r in rs])
        pts[method].append((fl, acc, f"K{K}" + (f",r{kr}" if kr < 1 else "")))
        print(f"{method:10}{K:>4}{kr:>6.2f}{acc:>8.3f}{fl:>9.1f}")

    # headline comparisons at matched FLOPs
    def frontier(method):
        p = sorted(pts[method]); return p
    plt.figure(figsize=(5.4, 4.0))
    style = {"uniform": ("o--", "#3b6fb0"), "relevance": ("s-", "#c0392b"),
             "fastv": ("^:", "#e08e0b"), "compose": ("D-", "#2ca02c")}
    for method in ["uniform", "fastv", "relevance", "compose"]:
        if method not in pts:
            continue
        p = sorted(pts[method])
        xs = [z[0] for z in p]; ys = [z[1] for z in p]
        m, c = style[method]
        lbl = {"uniform": "uniform (frames)", "fastv": "FastV (prune)",
               "relevance": "glance (ours)", "compose": "glance+FastV (ours)"}[method]
        plt.plot(xs, ys, m, color=c, lw=2, label=lbl, markersize=6)
    plt.xlabel("compute (TFLOPs per question, vision+LLM)")
    plt.ylabel("accuracy")
    plt.title(f"Accuracy vs FLOPs: selection vs pruning ({nq} Q)")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    out = figpath or os.path.join(run, "efficiency_pareto.png")
    plt.savefig(out, dpi=200); print(f"\nsaved {out}")

    # at the FLOPs of FastV's best accuracy, how does glance compare?
    if pts.get("fastv") and pts.get("relevance"):
        fv_best = max(pts["fastv"], key=lambda z: z[1])
        # glance point with <= that FLOPs, best acc
        cand = [z for z in pts["relevance"] if z[0] <= fv_best[0]]
        if cand:
            g = max(cand, key=lambda z: z[1])
            print(f"\nFastV best: acc={fv_best[1]:.3f} @ {fv_best[0]:.1f} TFLOPs")
            print(f"glance at <= that FLOPs: acc={g[1]:.3f} @ {g[0]:.1f} TFLOPs "
                  f"({'+' if g[1]>=fv_best[1] else ''}{g[1]-fv_best[1]:+.3f} acc, "
                  f"{fv_best[0]/g[0]:.1f}x less compute possible)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
