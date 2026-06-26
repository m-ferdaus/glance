"""Quantify the ADAPTIVE deployment policy: deviate from uniform only when the
relevance distribution is peaked (peakedness >= tau), else sample uniformly.
Because adaptive returns exactly the uniform or the relevance selection, its
accuracy is computed exactly from the uniform/relevance records plus per-question
peakedness, so we can sweep tau for free. We tune tau on a dev split (localizable)
and report on test (localizable) + a diffuse set, showing adaptive captures the
relevance win without regressing below uniform.

Run: python eval/adaptive_analysis.py LOCALIZABLE_RUN DIFFUSE_RUN
"""
import os
import sys
import json
import numpy as np


def load(run):
    rows = [json.loads(l) for l in open(os.path.join(run, "records.jsonl"))]
    for r in rows:
        r["uid"] = f"{r['video_id']}:{r['qid']}"
    return rows


def by_q(rows, budgets):
    """uid -> {budget -> {policy -> correct}, peak}"""
    d = {}
    for r in rows:
        e = d.setdefault(r["uid"], {"peak": r.get("peakedness", 0.0), "b": {}})
        e["b"].setdefault(r["budget"], {})[r["policy"]] = r["correct"]
    return d


def adaptive_acc(qd, budgets, tau):
    """mean accuracy of adaptive over budgets, and deviation rate."""
    accs, dev = [], []
    for K in budgets:
        cor = []
        for uid, e in qd.items():
            if K not in e["b"]:
                continue
            use_rel = e["peak"] >= tau
            pol = "relevance" if use_rel else "uniform"
            if pol in e["b"][K]:
                cor.append(e["b"][K][pol])
                if K == budgets[0]:
                    dev.append(use_rel)
        accs.append(np.mean(cor))
    return np.array(accs), float(np.mean(dev))


def mean_pol(qd, budgets, pol):
    return np.array([np.mean([e["b"][K][pol] for e in qd.values()
                              if K in e["b"] and pol in e["b"][K]]) for K in budgets])


def main(loc_run, dif_run):
    loc = load(loc_run); dif = load(dif_run)
    budgets = sorted({r["budget"] for r in loc})
    qloc = by_q(loc, budgets); qdif = by_q(dif, budgets)

    # split localizable into dev/test by uid hash for tau tuning
    uids = sorted(qloc)
    dev = {u: qloc[u] for i, u in enumerate(uids) if i % 2 == 0}
    test = {u: qloc[u] for i, u in enumerate(uids) if i % 2 == 1}

    taus = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    best_tau, best = None, -1
    for tau in taus:
        a, _ = adaptive_acc(dev, budgets, tau)
        if a.mean() > best:
            best, best_tau = a.mean(), tau
    print(f"tuned tau={best_tau} on localizable-dev\n")

    print(f"{'set':14}{'policy':10}" + "".join(f"{'K'+str(K):>8}" for K in budgets) + "   mean")
    for name, qd in [("localizable", test), ("diffuse", qdif)]:
        u = mean_pol(qd, budgets, "uniform")
        r = mean_pol(qd, budgets, "relevance")
        ad, dev_rate = adaptive_acc(qd, budgets, best_tau)
        for lbl, arr in [("uniform", u), ("relevance", r), ("adaptive", ad)]:
            print(f"{name:14}{lbl:10}" + "".join(f"{x:>8.3f}" for x in arr) + f"   {arr.mean():.3f}")
        print(f"{'':14}adaptive deviates from uniform on {dev_rate*100:.0f}% of questions\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
