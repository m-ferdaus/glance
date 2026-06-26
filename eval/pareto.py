"""Analyze a run's records.jsonl: accuracy-vs-compute Pareto, equal-budget win
table, per-type breakdown, paired significance vs uniform, and compute-savings
("X fewer frames for uniform's best accuracy"). Emits a figure + JSON + a
printed table.

Run: python eval/pareto.py results/nextqa_pilot
"""
from __future__ import annotations

import os
import sys
import json
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BASELINE = "uniform"


def load(run_dir):
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "records.jsonl"))]
    # NExT-QA `qid` is a per-video question index (0-14), NOT globally unique.
    # The unique question key is (video_id, qid).
    for r in rows:
        r["uid"] = f"{r['video_id']}:{r['qid']}"
    return rows


def acc_table(rows, policies, budgets, group=None):
    """Mean accuracy per (policy, budget), optional filter by question group."""
    tab = {}
    for pol in policies:
        for K in budgets:
            sub = [r for r in rows if r["policy"] == pol and r["budget"] == K
                   and (group is None or r.get("group") == group)]
            tab[(pol, K)] = (np.mean([r["correct"] for r in sub]) if sub else np.nan,
                             np.mean([r["vision_tokens"] for r in sub]) if sub else np.nan,
                             len(sub))
    return tab


def paired_pvalue(rows, pol, K):
    """McNemar-style paired test vs uniform at the same budget, matched by qid."""
    by_q = {}
    for r in rows:
        if r["budget"] != K:
            continue
        if r["policy"] in (pol, BASELINE):
            by_q.setdefault(r["uid"], {})[r["policy"]] = r["correct"]
    a = b = 0  # a: pol right & uniform wrong; b: pol wrong & uniform right
    for q, d in by_q.items():
        if pol in d and BASELINE in d:
            if d[pol] and not d[BASELINE]:
                a += 1
            elif not d[pol] and d[BASELINE]:
                b += 1
    if a + b == 0:
        return 1.0, a, b
    # exact binomial (McNemar)
    p = stats.binomtest(min(a, b), a + b, 0.5).pvalue
    return p, a, b


def interp_budget_for_acc(tab, pol, budgets, target_acc):
    """Smallest mean-vision-token cost at which `pol` reaches target_acc
    (linear interp between budget points on the acc-vs-cost curve)."""
    xs = [tab[(pol, K)][1] for K in budgets]   # cost
    ys = [tab[(pol, K)][0] for K in budgets]   # acc
    for i in range(len(budgets)):
        if ys[i] >= target_acc:
            if i == 0:
                return xs[i]
            y0, y1, x0, x1 = ys[i - 1], ys[i], xs[i - 1], xs[i]
            if y1 == y0:
                return x1
            t = (target_acc - y0) / (y1 - y0)
            return x0 + t * (x1 - x0)
    return np.inf


def main(run_dir):
    rows = load(run_dir)
    policies = sorted({r["policy"] for r in rows},
                      key=lambda p: (p != BASELINE, p))
    budgets = sorted({r["budget"] for r in rows})
    nq = len({r["uid"] for r in rows})
    tab = acc_table(rows, policies, budgets)

    out = {"run": run_dir, "n_questions": nq, "budgets": budgets,
           "policies": policies, "table": {}, "significance": {}, "savings": {}}

    print(f"\n=== {run_dir}  ({nq} questions) ===")
    print("accuracy @ budget (mean vision-tokens in parens)")
    hdr = f"{'policy':<10}" + "".join(f"{'K='+str(K):>14}" for K in budgets)
    print(hdr)
    for pol in policies:
        line = f"{pol:<10}"
        for K in budgets:
            acc, vt, n = tab[(pol, K)]
            line += f"{acc:>8.3f}({vt:4.0f})"
            out["table"][f"{pol}@{K}"] = dict(acc=float(acc), vtok=float(vt), n=n)
        print(line)

    # equal-budget significance vs uniform
    print("\nequal-budget win vs uniform (Δacc, McNemar p, [pol+/uni+ disagreements])")
    for pol in policies:
        if pol == BASELINE:
            continue
        line = f"{pol:<10}"
        for K in budgets:
            d = tab[(pol, K)][0] - tab[(BASELINE, K)][0]
            p, a, b = paired_pvalue(rows, pol, K)
            out["significance"][f"{pol}@{K}"] = dict(dacc=float(d), p=float(p), pol_only=a, uni_only=b)
            star = "*" if p < 0.05 else " "
            line += f"  K{K}:{d:+.3f}{star}"
        print(line)

    # compute savings: cost to reach uniform's best accuracy
    uni_best = max(tab[(BASELINE, K)][0] for K in budgets)
    uni_best_cost = min(tab[(BASELINE, K)][1] for K in budgets
                        if tab[(BASELINE, K)][0] >= uni_best - 1e-9)
    print(f"\nuniform best acc = {uni_best:.3f} at cost {uni_best_cost:.0f} vision-tokens")
    for pol in policies:
        if pol == BASELINE:
            continue
        cost = interp_budget_for_acc(tab, pol, budgets, uni_best)
        sav = uni_best_cost / cost if cost > 0 and np.isfinite(cost) else np.nan
        out["savings"][pol] = dict(cost_to_match_uniform_best=float(cost),
                                   speedup=float(sav))
        print(f"  {pol:<10} reaches {uni_best:.3f} at {cost:7.0f} tokens "
              f"-> {sav:.2f}x cheaper than uniform" if np.isfinite(sav)
              else f"  {pol:<10} never reaches uniform-best in this budget range")

    # figure: acc vs cost Pareto
    plt.figure(figsize=(5.2, 4.0))
    markers = {"uniform": "o", "motion": "s", "diversity": "^", "hybrid": "D",
               "relevance": "*", "relevance_div": "P", "learned": "X"}
    for pol in policies:
        xs = [tab[(pol, K)][1] for K in budgets]
        ys = [tab[(pol, K)][0] for K in budgets]
        plt.plot(xs, ys, marker=markers.get(pol, "o"),
                 label=pol + (" (baseline)" if pol == BASELINE else ""),
                 linewidth=2 if pol != BASELINE else 1.5,
                 linestyle="--" if pol == BASELINE else "-")
    plt.xlabel("mean vision tokens per question  (compute ∝ FLOPs)")
    plt.ylabel("accuracy")
    plt.title(f"{os.path.basename(run_dir)}: accuracy vs compute ({nq} Q)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    figpath = os.path.join(run_dir, "pareto.png")
    plt.savefig(figpath, dpi=150)
    print(f"\nsaved figure -> {figpath}")

    # per-type table (temporal vs causal vs descriptive)
    groups = sorted({r.get("group", "other") for r in rows})
    print("\nper-group accuracy at low budget (K=" + str(budgets[0]) +
          ") and mid budget:")
    midK = budgets[len(budgets) // 2]
    out["by_group"] = {}
    for g in groups:
        gtab = acc_table(rows, policies, [budgets[0], midK], group=g)
        ng = len({r["uid"] for r in rows if r.get("group") == g})
        print(f"  [{g}] n={ng}")
        for pol in policies:
            a0 = gtab[(pol, budgets[0])][0]
            a1 = gtab[(pol, midK)][0]
            print(f"     {pol:<10} K{budgets[0]}={a0:.3f}  K{midK}={a1:.3f}")
            out["by_group"].setdefault(g, {})[pol] = dict(low=float(a0), mid=float(a1))

    with open(os.path.join(run_dir, "analysis.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved analysis -> {os.path.join(run_dir, 'analysis.json')}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/nextqa_pilot")
