"""Evaluate the count/resolution trade under the pre-registered protocol.

tier is chosen on the DEV half and the number reported on the TEST half, one tier
for the whole curve (no per-budget tuning). Competitors are AKS at its best
threshold and Q-Frame, on the item-matched question set.

Run: python eval/restrade_analysis.py
"""
import json, glob, zlib
import numpy as np
from scipy.stats import binomtest

B = [1, 2, 4, 8, 16, 32]
AKS = [f"aks{t}" for t in ["00","04","08","12","16","20","24","28","32"]]
TIERS = ["mixA", "mixB", "mixC", "mixD", "mixE"]
UTIERS = ["ures1000", "ures0500", "ures0250", "ures0125"]
DIRS = ("needle_rand", "needle_unimid", "needle_aks", "needle_aks2", "needle_sota",
        "needle_res_a", "needle_res_b", "needle_res_c", "needle_res_d",
        "needle_mix_a", "needle_mix_b", "needle_mix_c")

rows = []
for d in DIRS:
    for f in glob.glob(f"results/{d}/records.jsonl"):
        for l in open(f):
            r = json.loads(l); r["uid"] = f"{r['video_id']}:{r['qid']}"
            r["split"] = "dev" if zlib.crc32(r["uid"].encode()) % 2 == 0 else "test"
            rows.append(r)

need = ["uniform", "relevance", "qframe", "aks00"] + TIERS + UTIERS
cov = {}
for r in rows:
    if r["budget"] == 1:
        cov.setdefault(r["policy"], set()).add(r["uid"])
keys = set.intersection(*[cov[p] for p in need if p in cov])
print(f"item-matched on {len(keys)} needle questions "
      f"(dev {sum(1 for k in keys if zlib.crc32(k.encode())%2==0)}, "
      f"test {sum(1 for k in keys if zlib.crc32(k.encode())%2==1)})\n")


def acc(pol, K, split=None, key="correct"):
    v = [r[key] for r in rows if r["policy"] == pol and r["budget"] == K
         and r["uid"] in keys and (split is None or r["split"] == split)]
    return float(np.mean(v)) if v else np.nan


def curve(pol, split=None, key="correct"):
    return [acc(pol, K, split, key) for K in B]


def pooled(pol, split=None, key="correct"):
    v = [r[key] for r in rows if r["policy"] == pol and r["uid"] in keys
         and (split is None or r["split"] == split)]
    return float(np.mean(v)) if v else np.nan


print(f"{'policy':<12}{'DEV pooled':>12}{'TEST pooled':>13}   TEST curve")
for p in TIERS + UTIERS:
    print(f"{p:<12}{pooled(p,'dev'):>12.3f}{pooled(p,'test'):>13.3f}   "
          + "".join(f"{x:>7.3f}" for x in curve(p, "test")))
print()
# AKS at its best threshold, chosen the same way
aks_dev = max(AKS, key=lambda p: pooled(p, "dev"))
for p, lab in [("uniform", "uniform"), ("relevance", "GLANCE-rel"),
               ("qframe", "Q-Frame"), (aks_dev, f"AKS ({aks_dev})")]:
    print(f"{lab:<12}{pooled(p,'dev'):>12.3f}{pooled(p,'test'):>13.3f}   "
          + "".join(f"{x:>7.3f}" for x in curve(p, "test")))

best = max(TIERS, key=lambda p: pooled(p, "dev"))
ubest = max(UTIERS, key=lambda p: pooled(p, "dev"))
print(f"\nDEV-chosen tier: {best}   (uniform control: {ubest})")
print(f"reported on TEST: {pooled(best,'test'):.3f}\n")


def paired(a, b):
    A = {(r["uid"], r["budget"]): r["correct"] for r in rows
         if r["policy"] == a and r["uid"] in keys and r["split"] == "test"}
    Bm = {(r["uid"], r["budget"]): r["correct"] for r in rows
          if r["policy"] == b and r["uid"] in keys and r["split"] == "test"}
    k = set(A) & set(Bm)
    w = sum(1 for x in k if A[x] > Bm[x]); l = sum(1 for x in k if Bm[x] > A[x])
    d = np.mean([A[x] - Bm[x] for x in k])
    p = binomtest(w, w + l, 0.5).pvalue if w + l else 1.0
    return d, w, l, float(p)


print("PRE-REGISTERED TESTS (TEST half, pooled over budgets):")
ok = True
for comp, lab in ((aks_dev, "AKS"), ("qframe", "Q-Frame")):
    d, w, l, p = paired(best, comp)
    hit = d > 0 and p < 0.05
    ok &= hit
    print(f"  {best} vs {lab:<9} {d:+.4f}  wins {w:4d} losses {l:4d}  p={p:.3g}"
          f"   {'PASS' if hit else 'fail'}")
d, w, l, p = paired(best, ubest)
print(f"  {best} vs control  {d:+.4f}  wins {w:4d} losses {l:4d}  p={p:.3g}"
      f"   {'PASS (gain is not just frame count)' if d > 0 and p < .05 else 'fail'}")
print(f"\nPRIMARY CRITERION: {'MET' if ok else 'NOT MET'}")
json.dump(dict(best=best, control=ubest, n=len(keys),
               test_curve=curve(best, "test"), test_pooled=pooled(best, "test"),
               aks=aks_dev), open("results/mixres.json", "w"), indent=2)
