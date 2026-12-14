"""CPU check of every selection rule used in the paper, in a few seconds.

No model, no video, no GPU. Builds a synthetic 216-frame candidate pool whose
frames 96-119 (one ninth of the pool, like the needle protocol) agree with the
question embedding, runs each rule at K = 1, 2, 4, 8, and checks the contract
every runner relies on: K sorted, in-range indices, distinct except for BOLT
(which, like the official code, may encode a dominant frame twice) and Q-Frame
(which returns more, lower-resolution frames for the same token budget). It then prints the
fraction of picked frames that land on the planted segment. The chance rate is
1/9 = 0.11; the numbers are a wiring check, not a result.

Run: python scripts/check_policies.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import policies as P

T, D, LO, HI = 216, 64, 96, 120
RULES = ["uniform", "uniform_mid", "random0", "relevance", "relevance_div", "relevance_sm",
         "relevance_causal", "aks00", "aks28", "adardkey", "qframe", "bolt25", "bolt30"]


def pool(seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=D)
    q /= np.linalg.norm(q)
    emb = rng.normal(size=(T, D))
    emb[LO:HI] += 2.0 * q                      # the planted, question-relevant segment
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return {"T": T, "motion": rng.random(T), "drift": rng.random(T), "emb": emb,
            "query_emb": q, "rng_seed": 12345}


def main():
    ctx = pool()
    budgets = (1, 2, 4, 8)
    print(f"{'rule':<18}" + "".join(f"  K={k:<3d}" for k in budgets))
    for name in RULES:
        cells = []
        for K in budgets:
            if name == "qframe":
                idx, tiers = P.select_qframe(ctx, K)
                assert len(idx) == len(tiers) and len(idx) >= K
            else:
                idx = P.select(name, ctx, K)
                assert len(idx) == K, (name, K, idx)
            idx = [int(i) for i in idx]
            uniq = idx if name.startswith("bolt") else sorted(set(idx))
            assert idx == sorted(uniq) and 0 <= idx[0] and idx[-1] < T, (name, K, idx)
            cells.append(np.mean([LO <= i < HI for i in idx]))
        print(f"{name:<18}" + "".join(f"  {c:5.2f}" for c in cells))
    print(f"\nall {len(RULES)} rules passed the index contract; chance hit rate = {(HI - LO) / T:.2f}")


if __name__ == "__main__":
    main()
