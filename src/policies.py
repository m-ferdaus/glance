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


def select_random(ctx, K, seed=0):
    """RANDOM sampling: K distinct indices drawn uniformly at random from the pool.

    This is the other content-agnostic baseline. It has the SAME expected
    coverage of any fixed target region as a uniform grid (both are independent
    of where the evidence lies, so E[recall] = K/T for both), but a different
    variance: the grid is deterministic given (T,K) and can systematically miss a
    short event that falls between its tines, whereas a random draw sometimes
    lands on it and sometimes misses it entirely. Reporting both separates
    "the policy found the evidence" from "the policy got lucky".

    `seed` is combined with the per-question `ctx['rng_seed']` so each question
    gets an independent draw while the whole run stays reproducible.
    """
    T = ctx["T"]
    if K >= T:
        return np.arange(T)
    rs = np.random.RandomState((int(ctx.get("rng_seed", 0)) * 1000003 + seed * 7919) % (2 ** 31 - 1))
    return np.sort(rs.choice(T, size=K, replace=False))



def select_uniform_mid(ctx, K):
    """Uniform sampling at BIN MIDPOINTS: the k-th of K frames sits at
    (k+0.5)T/K. The endpoint grid `linspace(0,T-1,K)` used by select_uniform
    degenerates to frame 0 at K=1 and to the two boundary frames at K=2, which
    understates the baseline exactly where the paper reports its largest gains.
    Midpoints avoid both, so we run this variant too and compare against the
    stronger of the two grids at every budget."""
    T = ctx["T"]
    if K >= T:
        return np.arange(T)
    idx = ((np.arange(K) + 0.5) * T / K).astype(int)
    return np.unique(np.clip(idx, 0, T - 1))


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



def select_aks(ctx, K, s_thr=0.8, max_level=4):
    """AKS / ADA -- our re-implementation of Adaptive Keyframe Sampling
    (Tang et al., CVPR 2025), the closest published competitor.

    AKS maximises prompt relevance PLUS temporal coverage, approximated by the
    ADA recursion (their Alg. 1): for a segment, compare the mean of its top-M
    relevance scores against the segment mean; if the gap clears s_thr the
    segment is judged "concentrated" and kept whole (its frames are taken by
    top-score), otherwise the segment is halved at its centre and the budget is
    halved with it, recursing to max_level. Frames are finally allocated to the
    surviving segments in proportion to segment length and taken top-score
    within each.

    Two deliberate porting choices, both stated in the paper:
      * scorer. AKS uses a cheap VL model (BLIP ITM or CLIP); we feed it the
        SAME CLIP relevance r_t that GLANCE uses, so the comparison isolates the
        selection rule rather than the front-end.
      * threshold scale. s_thr is calibrated for BLIP ITM scores, so we run the
        recursion on z-scored relevance, making s_thr scale-free (units of one
        standard deviation) and portable to cosine similarities.
    """
    T = ctx["T"]
    if K >= T:
        return np.arange(T)
    q, emb = ctx.get("query_emb"), ctx.get("emb")
    if q is None or emb is None:
        return select_uniform(ctx, K)
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    r = e @ (q / (np.linalg.norm(q) + 1e-8))
    z = (r - r.mean()) / (r.std() + 1e-8)

    def split(segs, level, M):
        done, todo = [], []
        for a, b in segs:
            sc = z[a:b]
            if len(sc) == 0:
                continue
            top = np.sort(sc)[::-1][: max(1, M)]
            gap = float(top.mean() - sc.mean())      # s_top - s_all
            if M <= 1 or gap >= s_thr or level >= max_level or b - a < 2:
                done.append((a, b))                  # concentrated: keep whole
            else:
                mid = (a + b) // 2
                todo += [(a, mid), (mid, b)]         # split at the centre
        if todo:
            done += split(todo, level + 1, max(1, M // 2))
        return done

    segs = split([(0, T)], 0, K)
    total = sum(b - a for a, b in segs) or 1
    sel = []
    for a, b in segs:
        mi = int(np.floor(K * (b - a) / total))
        if mi <= 0:
            continue
        sel += [int(a + i) for i in np.argsort(-z[a:b])[:mi]]
    if len(sel) < K:                                  # floor() can under-fill
        have = set(sel)
        for i in np.argsort(-z):
            if int(i) not in have:
                sel.append(int(i)); have.add(int(i))
            if len(sel) == K:
                break
    return np.array(sorted(sel[:K]))



def select_relevance_smooth(ctx, K, win_frac=0.04, min_gap_frac=0.0):
    """GLANCE-S: temporally SMOOTHED question relevance, then top-K.

    Two changes from select_relevance, both motivated by the comparison against
    AKS (Sec. on matched-budget comparison):

    (a) Smoothing. Answer evidence occupies a contiguous stretch of the stream,
        while per-frame CLIP relevance is noisy, so we average r_t over a window
        of w = win_frac * T frames before ranking. This denoises the score and
        sharpens the true segment, which is exactly the prior that makes a
        needle findable; AKS ranks raw per-frame scores and does not use it.

    (b) No forced temporal gap by default. select_relevance imposes a fixed
        min-gap of 0.34 T/K, which spreads glances and pushes them OFF a
        concentrated needle; measured offline it costs roughly half the
        achievable needle-recall. Coverage, when it is wanted, is better
        obtained from the diversity variant than from a constant gap.
    """
    T = ctx["T"]
    if K >= T:
        return np.arange(T)
    q, emb = ctx.get("query_emb"), ctx.get("emb")
    if q is None or emb is None:
        return select_uniform(ctx, K)
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    r = e @ (q / (np.linalg.norm(q) + 1e-8))
    w = max(3, int(round(win_frac * T)))
    if w > 1:
        pad = w // 2
        r = np.convolve(np.pad(r, (pad, pad), mode="edge"), np.ones(w) / w, mode="valid")[:T]
    min_gap = max(1, int(round(min_gap_frac * T / K)))
    return _greedy_peaks(r, K, T, min_gap)


def select_relevance_causal(ctx, K, min_gap_frac=0.34):
    """CAUSAL (online, single-pass) question-conditioned glancing.

    The offline policies above rank the *whole* pool and then take the top-K, so
    every candidate frame must already be in hand before the first glance is
    committed. This variant obeys the constraint an actual stream imposes: at
    time t only frames 1..t have been seen, and the glance/skip decision for
    frame t is irrevocable (once skipped the frame is gone, so there is no
    coming back for it).

    The rule is the standard budget-paced threshold with a secretary-style
    observation phase, which is the natural strong baseline here:
      (i)  observe the first f(K)=min(1/e, 1/(K+1)) of the stream without
           glancing, purely to estimate the relevance distribution (1/e is the
           optimal observation fraction for a single pick, and a larger budget
           can afford to start sooner);
      (ii) afterwards, with k_rem glances left and n_rem frames left, the
           affordable acceptance rate is p=k_rem/n_rem, so accept frame t when
           its relevance clears the (1-p) quantile of everything seen so far;
      (iii) if the budget would otherwise expire unspent, take what remains.
    Only the stream length T is used ahead of time, and only for pacing.
    """
    T = ctx["T"]
    if K >= T:
        return np.arange(T)
    q, emb = ctx.get("query_emb"), ctx.get("emb")
    if q is None or emb is None:
        return select_uniform(ctx, K)
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    score = e @ (q / (np.linalg.norm(q) + 1e-8))
    min_gap = max(1, int(round(min_gap_frac * T / K)))
    warm = max(1, int(round(min(1 / np.e, 1.0 / (K + 1)) * T)))

    sel, last = [], -(10 ** 9)
    for t in range(T):
        k_rem, n_rem = K - len(sel), T - t
        if k_rem <= 0:
            break
        if k_rem >= n_rem:                      # must take every remaining frame
            sel.append(t)
            last = t
            continue
        if t < warm or t - last < min_gap:      # observing, or inside the gap
            continue
        p = min(1.0, k_rem / n_rem)
        thr = float(np.quantile(score[: t + 1], 1.0 - p))
        if float(score[t]) >= thr:
            sel.append(t)
            last = t
    if len(sel) < K:                            # pad from the tail (already seen)
        have = set(sel)
        for t in range(T - 1, -1, -1):
            if len(sel) >= K:
                break
            if t not in have:
                sel.append(t)
                have.add(t)
    return np.array(sorted(sel[:K]))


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


def _random_seed(s):
    def f(ctx, K):
        return select_random(ctx, K, seed=s)
    return f



def select_adardkey(ctx, K, lam=None, tau_cov=0.30, eps=1e-6):
    """AdaRD-key -- our re-implementation of Adaptive Relevance-Diversity
    keyframe sampling (Liu et al., 2025), the second published competitor.

    AdaRD-key maximises a query-relevance term plus a LOG-DETERMINANT diversity
    term (a DPP-style volume, which unlike a pairwise max-similarity penalty
    rewards spreading over the whole embedding space rather than merely avoiding
    the nearest neighbour), and adds an ADAPTIVE fallback: when the query is
    uninformative it drops the relevance term and samples for coverage alone.

    Greedy maximisation of

        f(S) = sum_{t in S} r_t  +  lam * logdet(L_S),    L = e e^T + eps I

    which is submodular in the log-det term, so the greedy rule has the usual
    (1-1/e) guarantee and is what the paper actually runs. We track the Cholesky
    incrementally, so each step costs O(T|S|) rather than O(T|S|^3).

    The adaptive switch. AdaRD-key decides per video whether the query separates
    frames at all. We use the same peakedness statistic the rest of this paper
    uses -- the z-score of the most relevant frame -- and when it falls below
    tau_cov the relevance term is dropped. This is the mechanism the paper
    describes; the threshold is theirs in spirit, not a tuned constant, and
    Supp. reports the sweep.

    Porting choices are identical to our AKS port: the SAME CLIP relevance r_t
    that GLANCE uses, so the comparison isolates the selection rule, and lam is
    set on the z-scored scale so it is unit-free (default: 1.0, the balanced
    setting; the sweep is in the appendix).
    """
    T = ctx["T"]
    if K >= T:
        return np.arange(T)
    q, emb = ctx.get("query_emb"), ctx.get("emb")
    if q is None or emb is None:
        return select_uniform(ctx, K)
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    r = e @ (q / (np.linalg.norm(q) + 1e-8))
    z = (r - r.mean()) / (r.std() + 1e-8)
    if lam is None:
        lam = 1.0
    # adaptive switch: an uninformative query contributes nothing to ranking
    if float(z.max()) < tau_cov:
        z = np.zeros_like(z)

    # incremental Cholesky of L_S = e_S e_S^T + eps I; the marginal log-det gain
    # of adding t is log(d_t) where d_t is its residual norm against span(S)
    d = np.full(T, 1.0 + eps)                      # ||e_t||^2 + eps, e is unit
    C = np.zeros((K, T))                           # Cholesky rows
    sel = []
    for k in range(K):
        gain = z + lam * np.log(np.maximum(d, 1e-12))
        gain[sel] = -np.inf
        j = int(np.argmax(gain))
        sel.append(j)
        if k + 1 < K:
            # residual of every frame against the newly added direction
            num = (e @ e[j]) + eps * (np.arange(T) == j)
            if k > 0:
                num = num - C[:k, j] @ C[:k]
            cj = num / np.sqrt(max(d[j], 1e-12))
            C[k] = cj
            d = np.maximum(d - cj ** 2, 1e-12)
    return np.array(sorted(sel))


def select_bolt(ctx, K, alpha=3.0):
    """BOLT inverse transform sampling (Liu et al., CVPR 2025), the fourth published
    training-free competitor, ported onto the shared CLIP relevance.

    Follows the official implementation line for line (github.com/sming256/BOLT,
    select_frames.py, inverse_transform_sampling): min-max normalise the query-frame
    similarity to [0,1], raise it to the power alpha (published defaults: 2.5 for
    NExT-QA and EgoSchema, 3 for Video-MME and MLVU), normalise to a distribution,
    and read K frames off its CDF at the evenly spaced quantiles
    linspace(1/K, 1-1/K, K). Repeated indices are KEPT, as in the original: when a
    frame carries more than 1/K of the mass it is encoded more than once, so BOLT
    pays for K frames whatever it shows.

    Two porting choices, stated rather than hidden. (1) The signal is the same CLIP
    relevance r_t every selector here consumes (BOLT itself uses CLIP-L/14 cosine on
    a 1 fps pool with the question only; ours scores question + options on the
    benchmark's pool). (2) Below K=3 the original quantile grid degenerates ({1.0}
    at K=1 indexes past the last frame; {.5,.5} at K=2 encodes one frame twice), so
    there we use the midpoint quantiles (k+0.5)/K; BOLT itself is evaluated at
    K>=8, where the official grid is used unchanged.
    """
    T = ctx["T"]
    if K >= T:
        return np.arange(T)
    q, emb = ctx.get("query_emb"), ctx.get("emb")
    if q is None or emb is None:
        return select_uniform(ctx, K)
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    r = e @ (q / (np.linalg.norm(q) + 1e-8))
    s = r - r.min()
    s = s / (s.max() + 1e-12)
    s = s ** alpha
    if s.sum() <= 0:
        return select_uniform(ctx, K)
    cdf = np.cumsum(s / s.sum())
    # the official grid degenerates below K=3 ({1.0} at K=1, {.5,.5} at K=2: one
    # frame paid for twice), so there we use the midpoint quantiles (k+.5)/K
    u = np.linspace(1.0 / K, 1.0 - 1.0 / K, K) if K >= 3 else (np.arange(K) + 0.5) / K
    idx = np.searchsorted(cdf, u)
    return np.minimum(idx, T - 1).astype(int)


# Q-Frame allocates a per-frame RESOLUTION as well as choosing frames, so its
# cost is set by the token budget rather than the frame count. These are the
# token multipliers of the three tiers relative to the paper's fixed resolution.
QFRAME_TIERS = (2.0, 1.0, 0.5)


def select_qframe(ctx, K, tiers=QFRAME_TIERS, gamma=0.5):
    """Q-Frame -- our re-implementation of query-aware frame selection with
    multi-resolution adaptation (Zhong et al., 2025), the third competitor.

    Q-Frame's idea is that a frame budget is the wrong budget: given a fixed
    number of visual TOKENS, the most query-relevant frames should be encoded at
    high resolution and marginal ones cheaply, so the same token budget can cover
    MORE frames. It scores frames with a text-image model, keeps the top ones,
    and assigns each to a resolution tier by relevance rank.

    Returned here as (indices, tier_multipliers) so the runner can honour the
    token budget: we choose the number of frames n and their tier assignment so
    that sum of multipliers is <= K, i.e. Q-Frame is charged EXACTLY the vision
    tokens a K-frame selection at the paper's fixed resolution would cost. That
    is the only fair way to put a multi-resolution method on a token axis, and it
    is what makes the comparison matched-budget rather than matched-frame.

    gamma is the FRACTION OF THE TOKEN BUDGET spent on the high-resolution head;
    the remainder buys as many low-resolution frames as it can, and any leftover
    is spent upgrading frames in relevance order so the budget is filled rather
    than under-spent (an under-spent budget would flatter the method, since it
    would be charged K and use less).
    """
    T = ctx["T"]
    q, emb = ctx.get("query_emb"), ctx.get("emb")
    if q is None or emb is None:
        return select_uniform(ctx, K), np.ones(min(K, T))
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    r = e @ (q / (np.linalg.norm(q) + 1e-8))
    hi, mid, lo = tiers

    n_hi = int(gamma * K // hi)
    n_lo = int((K - n_hi * hi) // lo)
    n = min(T, max(1, n_hi + n_lo))
    n_hi = min(n_hi, n)
    mult = np.concatenate([np.full(n_hi, hi), np.full(n - n_hi, lo)])[:n]
    # spend the remainder upgrading in relevance order, cheapest step first
    left = K - float(mult.sum())
    ladder = {lo: mid, mid: hi}
    changed = True
    while left > 1e-9 and changed:
        changed = False
        for i in range(n):
            nxt = ladder.get(float(mult[i]))
            if nxt is not None and nxt - mult[i] <= left + 1e-9:
                left -= nxt - mult[i]
                mult[i] = nxt
                changed = True
                if left <= 1e-9:
                    break
    order = np.argsort(-r)[:n]              # frames, most relevant first
    keep = np.sort(order)                   # chronological, as everywhere else
    o = np.argsort(np.argsort(order))       # rank of each kept frame
    tier_by_rank = mult
    tier_chrono = np.empty(n)
    for rank, idx in enumerate(order):
        tier_chrono[int(np.where(keep == idx)[0][0])] = tier_by_rank[rank]
    return keep, tier_chrono



def select_res(ctx, K, tier=1.0, agnostic=False, min_tokens=16):
    """Spend a TOKEN budget as count x resolution, instead of as a frame count.

    Every selector in this literature takes a frame budget K and encodes K frames
    at whatever resolution the pipeline happens to use. Q-Frame showed that the
    split matters: at one frame's worth of tokens, two half-resolution frames beat
    one full-resolution frame on a localization task, because two draws intersect a
    contiguous target more often than one. It fixed the trade at three tiers and a
    fixed head fraction.

    Nobody swept it. This policy exposes the trade as a single knob: given a budget
    of K frames' worth of tokens, encode n = K/tier frames at `tier` times the
    baseline per-frame resolution. tier=1 is the conventional setting, tier=0.5
    doubles the frame count at half resolution, tier=2 halves it at double
    resolution. Selection is plain top-n relevance with NO temporal gap, since the
    diagnostic is unambiguous that the gap costs recall in the concentrated regime.

    `agnostic=True` runs the same sweep on a uniform grid, which is the control
    that decides whether any gain belongs to the resolution trade or to selection.

    Returns (indices, per-frame tier multipliers), like select_qframe.
    """
    T = ctx["T"]
    n = max(1, int(K / tier))
    n = min(n, T)
    if agnostic or ctx.get("query_emb") is None or ctx.get("emb") is None:
        idx = ((np.arange(n) + 0.5) * T / n).astype(int)
        idx = np.unique(np.clip(idx, 0, T - 1))
    else:
        e = ctx["emb"] / (np.linalg.norm(ctx["emb"], axis=1, keepdims=True) + 1e-8)
        q = ctx["query_emb"] / (np.linalg.norm(ctx["query_emb"]) + 1e-8)
        idx = np.sort(np.argsort(-(e @ q))[:n])
    return idx, np.full(len(idx), float(tier))


def _res(tier, agnostic):
    return lambda ctx, K, **kw: select_res(ctx, K, tier=tier, agnostic=agnostic, **kw)



def select_mixres(ctx, K, hi=1.0, lo=0.5, head=0.5):
    """Head/tail resolution allocation: a sharp look plus cheap coverage.

    Round one of the resolution sweep found an interior optimum -- accuracy peaks
    at tier 0.5 and falls as frames get cheaper, even though recall keeps rising --
    and that Q-Frame beats any uniform tier because its allocation is MIXED: the
    most relevant frames at high resolution, the rest cheaply. This exposes that
    shape as two knobs: `head` is the fraction of the token budget spent on the
    high-resolution frames, `hi`/`lo` are the two tiers.

    Frames are chosen by top-n relevance with no temporal gap; the budget is in
    tokens, so n follows from the allocation rather than being fixed at K.
    """
    T = ctx["T"]
    # the budget is a hard ceiling: a high tier that does not fit is not used at
    # all, otherwise the smallest budgets would be silently overspent
    n_hi = int(head * K / hi) if hi <= K else 0
    n_lo = max(0, int((K - n_hi * hi) / lo))
    if n_hi + n_lo == 0:
        n_hi, n_lo = 0, max(1, int(K / lo))
    n = min(T, n_hi + n_lo)
    n_hi = min(n_hi, n)
    q, emb = ctx.get("query_emb"), ctx.get("emb")
    if q is None or emb is None:
        order = ((np.arange(n) + 0.5) * T / n).astype(int)
    else:
        e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        order = np.argsort(-(e @ (q / (np.linalg.norm(q) + 1e-8))))[:n]
    tier_by_rank = np.concatenate([np.full(n_hi, hi), np.full(n - n_hi, lo)])
    keep = np.sort(order)
    tier = np.empty(n)
    for rank, idx in enumerate(order):
        tier[int(np.where(keep == idx)[0][0])] = tier_by_rank[rank]
    return keep, tier


def _mix(hi, lo, head):
    return lambda ctx, K, **kw: select_mixres(ctx, K, hi=hi, lo=lo, head=head, **kw)



def select_schedres(ctx, K, a=0.5, b=0.10, lo=0.25, hi=1.0):
    """Let the count/resolution trade depend on the BUDGET, not just the policy.

    Q-Frame fixes the trade at one head fraction and our own tier sweep fixed it at
    one tier for the whole curve. Neither is right: on the needle protocol the trade
    pays at small budgets (Q-Frame beats AKS by 6.0 points at K=1) and stops paying
    at large ones (it loses by 1.3 at K=16), which is the interior optimum of the
    tier sweep seen along the budget axis. Two draws intersect a contiguous target
    far more often than one, but once the budget already covers the target several
    times over, spending it on resolution beats spending it on more looks.

    So the tier rises with the budget,

        tau(K) = clip(a + b*log2(K), lo, hi),

    and the policy encodes n = K/tau(K) frames at tau(K) times the baseline
    resolution, chosen by top-n relevance with NO temporal gap (the gap costs recall
    in the concentrated regime, which is why AKS's best setting here is its
    gap-free TOP limit).

    The ranking is therefore plain top-K relevance. What is new is the schedule.
    """
    T = ctx["T"]
    tier = float(np.clip(a + b * np.log2(max(K, 1)), lo, hi))
    n = max(1, min(T, int(K / tier)))
    q, emb = ctx.get("query_emb"), ctx.get("emb")
    if q is None or emb is None:
        idx = ((np.arange(n) + 0.5) * T / n).astype(int)
        idx = np.unique(np.clip(idx, 0, T - 1))
    else:
        e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        idx = np.sort(np.argsort(-(e @ (q / (np.linalg.norm(q) + 1e-8))))[:n])
    return idx, np.full(len(idx), tier)


def _sched(a, b):
    return lambda ctx, K, **kw: select_schedres(ctx, K, a=a, b=b, **kw)


REGISTRY = {
    "uniform": select_uniform,
    "uniform_mid": select_uniform_mid,
    "random": select_random,
    "motion": select_motion,
    "drift": select_drift,
    "diversity": select_diversity,
    "hybrid": select_hybrid,
    "relevance": select_relevance,
    "relevance_div": select_relevance_div,
    "relevance_sm": select_relevance_smooth,
    "relevance_sm_div": lambda ctx, K: select_relevance_smooth(ctx, K, min_gap_frac=0.15),
    "aks": select_aks,
    "adardkey": select_adardkey,
    # BOLT at its two published powers: 2.5 (NExT-QA, EgoSchema), 3 (Video-MME, MLVU)
    "bolt25": lambda ctx, K: select_bolt(ctx, K, alpha=2.5),
    "bolt30": lambda ctx, K: select_bolt(ctx, K, alpha=3.0),
    "relevance_causal": select_relevance_causal,
    "adaptive": select_adaptive,
    "cov": select_cov,
}
# independent random draws, so the run also reports the spread of the random
# baseline rather than a single lucky or unlucky draw
for _s in range(5):
    REGISTRY[f"random{_s}"] = _random_seed(_s)


def _aks_thr(th):
    def f(ctx, K):
        return select_aks(ctx, K, s_thr=th)
    return f


# AKS threshold sweep: s_thr is a tuned hyper-parameter in the original paper,
# so we report AKS at its best per-benchmark setting rather than one guess.
# On z-scored relevance the ADA statistic mean(top-M z)-mean(z) runs ~1.5-2.8,
# so thresholds below ~1.6 never trigger the split branch and AKS collapses to
# its own TOP limit (lambda->0). The sweep therefore spans both regimes:
# 0.0 = TOP (pure relevance), 2.0-3.2 = coverage-splitting, large = BIN/uniform.
for _t in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2):
    REGISTRY[f"aks{str(_t).replace('.','')}"] = _aks_thr(_t)


def select(name, ctx, K, **kw):
    return REGISTRY[name](ctx, K, **kw)

def _sm_gap(w_frac, g_frac):
    def f(ctx, K):
        return select_relevance_smooth(ctx, K, win_frac=w_frac, min_gap_frac=g_frac)
    return f


# Smoothing finds the needle but clusters the picks on one moment (measured mean
# spacing 4 frames), which wastes budget on near-duplicates; a gap spreads them
# but too large a gap pushes them off the needle. The trade-off is swept directly
# on ACCURACY, since needle-recall alone does not capture redundancy.
for _w in (0.0, 0.04):
    for _g in (0.05, 0.10, 0.15, 0.20, 0.30):
        REGISTRY[f"sm{int(_w*100):02d}g{int(_g*100):02d}"] = _sm_gap(_w, _g)


def _reldiv_lam(lam):
    def f(ctx, K):
        return select_relevance_div(ctx, K, lam=lam)
    return f


# diversity weight lambda of Eq. (MMR): reported as a sensitivity curve rather
# than a single tuned value
for _l in (0.1, 0.3, 0.5, 0.7, 0.9):
    REGISTRY[f"rdiv{int(_l*10)}"] = _reldiv_lam(_l)


def _adard_lam(l):
    return lambda ctx, K, **kw: select_adardkey(ctx, K, lam=l, **kw)


for _l in (0.25, 0.5, 1.0, 2.0, 4.0):
    REGISTRY[f"ard{str(_l).replace('.','')}"] = _adard_lam(_l)


# the count/resolution trade, swept: tier x {question-conditioned, uniform grid}
for _t in (2.0, 1.0, 0.5, 0.25, 0.125):
    _tag = f"{int(_t*1000):04d}"
    REGISTRY[f"res{_tag}"] = _res(_t, False)
    REGISTRY[f"ures{_tag}"] = _res(_t, True)


# round-2 allocation-shape search, five configurations fixed in advance
for _tag, _cfg in (("A", (1.0, 0.5, 0.50)), ("B", (1.0, 0.5, 0.25)),
                   ("C", (2.0, 0.5, 0.25)), ("D", (1.0, 0.25, 0.50)),
                   ("E", (2.0, 1.0, 0.50))):
    REGISTRY[f"mix{_tag}"] = _mix(*_cfg)


# round-3 schedules, four candidates fixed in PREREGISTER_sched.md
for _tag, (_a, _b) in (("S1", (0.45, 0.11)), ("S2", (0.50, 0.10)),
                       ("S3", (0.35, 0.13)), ("S4", (0.60, 0.08))):
    REGISTRY[f"sched{_tag}"] = _sched(_a, _b)
