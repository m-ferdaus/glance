"""What does the SELECTION RULE itself cost?

The paper charges frame decoding and the front-end embedding pass, and reports
end-to-end latency, memory and throughput. It does not measure the cost of the
selection algorithm, which it dismisses as "negligible beside one VLM forward".
A reviewer asked for the computation overhead of the alternatives to uniform and
random, and the dismissal is exactly the kind of unmeasured claim this paper
criticises elsewhere -- the rules differ in complexity by more than a constant:

  uniform / random   O(K), no signal needed, no pool decode
  GLANCE-rel         O(T log T) sort, plus a linear scan for the temporal gap
  GLANCE-rel+div     O(T K) greedy MMR, one pass over the pool per pick
  AKS                O(T log T) per recursion level, at most `max_level` levels
  AdaRD-key          O(T K) greedy with an incremental Cholesky, plus a T x |S|
                     inner product at every pick -- the most expensive of the four
  Q-Frame            O(T log T) plus a linear search over frame counts

Contexts are real: pools are decoded from the needle protocol's videos and
embedded with the same frozen CLIP the policies consume, so the timings include
the actual array sizes rather than synthetic ones. Only the SELECT call is timed;
decode and embedding are charged separately (Eq. 3) and are identical for every
pool-ranking policy.

Run: CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       python scripts/measure_selection_overhead.py --out results/sel_overhead
"""
from __future__ import annotations

import os, sys, json, time, argparse, zlib
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.video_io import decode_video, motion_energy
from src import policies as P
from eval.nextqa import load_nextqa_mc

POLICIES = [("uniform", "uniform grid"), ("random", "random"),
            ("relevance", "GLANCE-rel"), ("relevance_div", "GLANCE-rel+div"),
            ("aks00", "AKS"), ("adardkey", "AdaRD-key"), ("qframe", "Q-Frame")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_pools", type=int, default=20)
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--budgets", default="1,2,4,8,16,32")
    ap.add_argument("--frames_per_clip", type=int, default=24)
    ap.add_argument("--distractors", type=int, default=8)
    ap.add_argument("--out", default="results/sel_overhead")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    budgets = [int(x) for x in a.budgets.split(",")]

    items = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet", "data/nextqa",
                           n=None, seed=0, types=["temporal", "descriptive"])
    import random as _r
    rng = _r.Random(0); rng.shuffle(items)

    from src.frontend import FrameEmbedder
    emb_model = FrameEmbedder(device="cuda")

    ctxs = []
    for it in items:
        if len(ctxs) >= a.n_pools:
            break
        pool = []
        srcs = [it] + [items[(items.index(it) + j + 1) % len(items)] for j in range(a.distractors)]
        for s in srcs:
            fr, _ = decode_video(s["video_path"], target_fps=2.0, max_frames=256, long_side=320)
            if len(fr) > a.frames_per_clip:
                idx = np.linspace(0, len(fr) - 1, a.frames_per_clip).round().astype(int)
                fr = [fr[i] for i in idx]
            pool += fr
        if len(pool) < 100:
            continue
        e = emb_model.embed(pool)
        q = emb_model.embed_text(it["question"] + " " + " ".join(it["options"]))[0]
        ctxs.append({"T": len(pool), "emb": e, "query_emb": q,
                     "motion": motion_energy(pool), "drift": emb_model.drift(e),
                     "rng_seed": zlib.crc32(str(len(ctxs)).encode())})
        print(f"  pool {len(ctxs)}/{a.n_pools}: T={len(pool)}", flush=True)

    T = float(np.mean([c["T"] for c in ctxs]))
    print(f"\n[overhead] {len(ctxs)} real pools, mean T={T:.0f}, {a.reps} reps\n", flush=True)

    res = {"n_pools": len(ctxs), "mean_T": T, "reps": a.reps, "ms": {}}
    print(f"  {'policy':<16}" + "".join(f"{('K='+str(K)):>9}" for K in budgets))
    for pol, lab in POLICIES:
        row = []
        for K in budgets:
            ts = []
            for c in ctxs:
                for _ in range(2):                       # warm the caches
                    _ = P.select_qframe(c, K) if pol == "qframe" else P.select(pol, c, K)
                t0 = time.perf_counter()
                for _ in range(a.reps):
                    _ = P.select_qframe(c, K) if pol == "qframe" else P.select(pol, c, K)
                ts.append((time.perf_counter() - t0) / a.reps * 1e3)
            row.append(float(np.median(ts)))
            res["ms"][f"{pol}@{K}"] = row[-1]
        print(f"  {lab:<16}" + "".join(f"{x:>9.3f}" for x in row), flush=True)

    # against the measured VLM forward and the front-end pass at the same T
    dc = json.load(open("results/decode_cost/decode_cost.json"))
    vlm = dc["gpu"]["vlm_ms"]; fe = dc["gpu"]["clip_pool_ms"]["216"]
    res["vlm_ms"] = vlm; res["frontend_ms"] = fe
    print(f"\n  reference at T={int(T)}: front-end {fe:.0f} ms, "
          f"VLM forward {vlm['1']:.0f} ms (K=1) to {vlm['32']:.0f} ms (K=32)")
    print(f"  {'policy':<16}" + "".join(f"{('K='+str(K)):>9}" for K in budgets) + "   (% of VLM forward)")
    for pol, lab in POLICIES:
        print(f"  {lab:<16}" + "".join(f"{100*res['ms'][f'{pol}@{K}']/vlm[str(K)]:>8.2f}%"
                                       for K in budgets))
    json.dump(res, open(os.path.join(a.out, "sel_overhead.json"), "w"), indent=2)
    print(f"\n-> {a.out}/sel_overhead.json")


if __name__ == "__main__":
    main()
