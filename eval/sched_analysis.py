"""Round 3 under the pre-registered protocol (PREREGISTER_sched.md).

The schedule is chosen on the FRESH dev half and reported on the FRESH test half.
The seed-0 needle split used by rounds 1 and 2 is not touched.

Run: python eval/sched_analysis.py
"""
import json, glob, zlib
import numpy as np
from scipy.stats import binomtest

B = [1, 2, 4, 8, 16, 32]
SCHED = ["schedS1", "schedS2", "schedS3", "schedS4"]
AKS = ["aks00", "aks08", "aks16", "aks24", "aks32"]
DIRS = ("fresh_base", "fresh_sched_a", "fresh_sched_b", "fresh_aks_a", "fresh_aks_b")

rows = []
for d in DIRS:
    for f in glob.glob(f"results/{d}/records.jsonl"):
        for l in open(f):
            r = json.loads(l); r["uid"] = f"{r['video_id']}:{r['qid']}"
            r["split"] = "dev" if zlib.crc32(r["uid"].encode()) % 2 == 0 else "test"
            rows.append(r)
if not rows:
    raise SystemExit("no fresh records yet")

cov = {}
for r in rows:
    if r["budget"] == 1:
        cov.setdefault(r["policy"], set()).add(r["uid"])
need = ["uniform", "relevance", "qframe", "aks00"] + SCHED
missing = [p for p in need if p not in cov]
if missing:
    raise SystemExit(f"still running, missing: {missing}")
keys = set.intersection(*[cov[p] for p in need])
dev = {k for k in keys if zlib.crc32(k.encode()) % 2 == 0}
print(f"fresh needle set: {len(keys)} item-matched questions "
      f"(dev {len(dev)}, test {len(keys)-len(dev)})\n")


def pooled(pol, split):
    v = [r["correct"] for r in rows if r["policy"] == pol and r["uid"] in keys
         and r["split"] == split]
    return float(np.mean(v)) if v else np.nan


def curve(pol, split="test"):
    return [float(np.mean([r["correct"] for r in rows if r["policy"] == pol
            and r["budget"] == K and r["uid"] in keys and r["split"] == split] or [np.nan]))
            for K in B]


aks_dev = max(AKS, key=lambda p: pooled(p, "dev")) if all(p in cov for p in AKS[:1]) else "aks00"
best = max(SCHED, key=lambda p: pooled(p, "dev"))

print(f"{'policy':<12}{'DEV':>8}{'TEST':>8}   TEST curve")
for p, lab in [("uniform", "uniform"), ("relevance", "GLANCE-rel"),
               (aks_dev, f"AKS({aks_dev[3:]})"), ("qframe", "Q-Frame")] + \
              [(p, p) for p in SCHED]:
    mark = "  <- dev-chosen" if p == best else ""
    print(f"{lab:<12}{pooled(p,'dev'):>8.3f}{pooled(p,'test'):>8.3f}   "
          + "".join(f"{x:>7.3f}" for x in curve(p)) + mark)


def paired(a, b):
    A = {(r["uid"], r["budget"]): r["correct"] for r in rows
         if r["policy"] == a and r["uid"] in keys and r["split"] == "test"}
    Bm = {(r["uid"], r["budget"]): r["correct"] for r in rows
          if r["policy"] == b and r["uid"] in keys and r["split"] == "test"}
    k = set(A) & set(Bm)
    w = sum(1 for x in k if A[x] > Bm[x]); l = sum(1 for x in k if Bm[x] > A[x])
    d = float(np.mean([A[x] - Bm[x] for x in k]))
    return d, w, l, (float(binomtest(w, w + l, 0.5).pvalue) if w + l else 1.0)


print(f"\nPRE-REGISTERED TEST (fresh TEST half, pooled over budgets), {best}:")
passed = True
for comp, lab in ((aks_dev, "AKS"), ("qframe", "Q-Frame"), ("relevance", "GLANCE-rel")):
    d, w, l, p = paired(best, comp)
    hit = d > 0 and p < 0.05
    if lab != "GLANCE-rel":
        passed &= hit
    print(f"  vs {lab:<11}{d:+.4f}  wins {w:4d} losses {l:4d}  p={p:.3g}"
          f"   {'PASS' if hit else 'fail'}")
print(f"\nPRIMARY CRITERION: {'MET' if passed else 'NOT MET'}")
json.dump(dict(best=best, aks=aks_dev, n=len(keys),
               dev={p: pooled(p, "dev") for p in SCHED + ["qframe", aks_dev, "relevance"]},
               test={p: pooled(p, "test") for p in SCHED + ["qframe", aks_dev, "relevance"]},
               curve=curve(best)), open("results/sched.json", "w"), indent=2)
