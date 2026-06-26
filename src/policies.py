"""Frame-selection policies. Each policy receives a `ctx` describing the
candidate pool + cheap signals and a budget K, and returns the sorted indices of
the K frames to encode with the VLM. All policies are matched at equal K (equal
frame budget) so the comparison is purely *which* frames, not how many.

ctx keys:
  T          int            pool size
  motion     [T] float      motion energy (cheap, frame-diff)
  drift      [T] float      appearance drift (cheap; embedding or color-hist)
  emb        [T,D] or None   per-frame embeddings (for diversity / FPS)
"""
from __future__ import annotations

import numpy as np


def select_uniform(ctx, K):
    T = ctx["T"]
    if K >= T:
        return np.arange(T)
    return np.linspace(0, T - 1, K).round().astype(int)


def _greedy_peaks(score, K, T, min_gap):
    """Pick K highest-score frames with a minimum temporal gap; relax the gap if
    it would leave the budget unfilled (so K is always met when K<=T)."""
    order = np.argsort(-score)
    while True:
        sel = []
        for i in order:
            if all(abs(int(i) - j) >= min_gap for j in sel):
                sel.append(int(i))
            if len(sel) == K:
                break
        if len(sel) == K or min_gap <= 1:
            # fill any remainder with the next-highest-scoring unused frames
            if len(sel) < K:
                for i in order:
                    if int(i) not in sel:
                        sel.append(int(i))
                    if len(sel) == K:
                        break
            return np.array(sorted(sel[:K]))
        min_gap = max(1, min_gap // 2)


def select_motion(ctx, K, min_gap_frac=0.5):
    T, motion = ctx["T"], ctx["motion"]
    if K >= T:
        return np.arange(T)
    min_gap = max(1, int(round(min_gap_frac * T / K)))
    return _greedy_peaks(motion, K, T, min_gap)


def select_drift(ctx, K, min_gap_frac=0.5):
    T, drift = ctx["T"], ctx["drift"]
    if K >= T:
        return np.arange(T)
    min_gap = max(1, int(round(min_gap_frac * T / K)))
    return _greedy_peaks(drift, K, T, min_gap)


def select_diversity(ctx, K):
    """Farthest-point sampling on per-frame embeddings: classic keyframe / drop-
    near-duplicates baseline. Falls back to color-hist drift if no embeddings."""
    T = ctx["T"]
    if K >= T:
        return np.arange(T)
    emb = ctx.get("emb")
    if emb is None:
        return select_drift(ctx, K)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    # seed with the two temporal endpoints to guarantee coverage of start/end
    sel = [0, T - 1]
    d = np.minimum(1 - emb @ emb[0], 1 - emb @ emb[T - 1])
    while len(sel) < K:
        nxt = int(np.argmax(d))
        if nxt in sel:
            d[nxt] = -1
            continue
        sel.append(nxt)
        d = np.minimum(d, 1 - emb @ emb[nxt])
    return np.array(sorted(sel[:K]))


def select_hybrid(ctx, K, w_motion=1.0, w_drift=1.0):
    """Cheap content score = normalized motion + drift, then greedy peaks with a
    temporal-coverage gap. A strong training-free policy and the warm-start
    target the learned GRU should beat or match at lower cost."""
    T = ctx["T"]
    if K >= T:
        return np.arange(T)

    def z(x):
        x = np.asarray(x, np.float64)
        s = x.std()
        return (x - x.mean()) / s if s > 1e-8 else np.zeros_like(x)

    score = w_motion * z(ctx["motion"]) + w_drift * z(ctx["drift"])
    min_gap = max(1, int(round(0.5 * T / K)))
    return _greedy_peaks(score, K, T, min_gap)


def select_relevance(ctx, K, min_gap_frac=0.34):
    """QUESTION-CONDITIONED: score each frame by CLIP similarity to the question
    (ctx['query_emb']) and pick the top-K most relevant frames, with a temporal
    gap so they don't all clump on one moment. This is the cheap, training-free
    instantiation of the glance thesis ("is looking here worth it *for this
    question*"). The learned GRU policy generalizes it to the streaming setting.
    Falls back to diversity if no query embedding is present."""
    T = ctx["T"]
    if K >= T:
        return np.arange(T)
    q = ctx.get("query_emb")
    emb = ctx.get("emb")
    if q is None or emb is None:
        return select_diversity(ctx, K)
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    qn = q / (np.linalg.norm(q) + 1e-8)
    score = e @ qn
    min_gap = max(1, int(round(min_gap_frac * T / K)))
    return _greedy_peaks(score, K, T, min_gap)


def select_relevance_div(ctx, K, lam=0.5):
    """Relevance + diversity (MMR-style): pick frames that are both question-
    relevant and non-redundant. Greedy max-marginal-relevance."""
    T = ctx["T"]
    if K >= T:
        return np.arange(T)
    q, emb = ctx.get("query_emb"), ctx.get("emb")
    if q is None or emb is None:
        return select_diversity(ctx, K)
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    qn = q / (np.linalg.norm(q) + 1e-8)
    rel = e @ qn
    sel = [int(np.argmax(rel))]
    while len(sel) < K:
        red = np.max(e @ e[sel].T, axis=1)         # similarity to chosen set
        mmr = lam * rel - (1 - lam) * red
        for s in sel:
            mmr[s] = -1e9
        sel.append(int(np.argmax(mmr)))
    return np.array(sorted(sel[:K]))


def relevance_peakedness(ctx):
    """How peaked is the question-relevance distribution over the pool: the z-score
    of the most-relevant frame, (max(r)-mean(r))/std(r). High = a clear moment
    stands out; low = relevance is uninformative and uniform is safe."""
    q, emb = ctx.get("query_emb"), ctx.get("emb")
    if q is None or emb is None:
        return 0.0
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    r = e @ (q / (np.linalg.norm(q) + 1e-8))
    s = r.std()
    return float((r.max() - r.mean()) / s) if s > 1e-8 else 0.0


def select_adaptive(ctx, K, tau=2.0):
    """Deployment policy: deviate from uniform ONLY when the relevance
    distribution is peaked (peakedness >= tau), otherwise sample uniformly. This
    never regresses below uniform on diffuse questions while capturing the win on
    localizable ones. tau is tuned on a dev split."""
    if relevance_peakedness(ctx) >= tau:
        return select_relevance(ctx, K)
    return select_uniform(ctx, K)


def select_cov(ctx, K):
    """Coverage-guaranteed deployment policy: spend half the budget on the most
    question-relevant frames and half on uniform coverage. This keeps the upside
    of glancing on localizable questions while never giving up more than half the
    even coverage that makes uniform safe on diffuse questions."""
    T = ctx["T"]
    if K >= T:
        return np.arange(T)
    kr = K // 2
    ku = K - kr
    rel = list(select_relevance(ctx, kr)) if kr > 0 else []
    uni = list(select_uniform(ctx, ku))
    sel = list(dict.fromkeys(rel + uni))           # dedup, preserve order
    if len(sel) < K:                                # backfill from uniform-dense
        for i in select_uniform(ctx, min(T, K * 2)):
            if int(i) not in sel:
                sel.append(int(i))
            if len(sel) == K:
                break
    return np.array(sorted(int(i) for i in sel[:K]))


REGISTRY = {
    "uniform": select_uniform,
    "motion": select_motion,
    "drift": select_drift,
    "diversity": select_diversity,
    "hybrid": select_hybrid,
    "relevance": select_relevance,
    "relevance_div": select_relevance_div,
    "adaptive": select_adaptive,
    "cov": select_cov,
}


def select(name, ctx, K, **kw):
    return REGISTRY[name](ctx, K, **kw)
