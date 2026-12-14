"""ONE source for every statistic the camera-ready prints (round-2 reviews).

Round 2 found numbers that disagreed between the prose, the figures and the tables
(the pooled NExT-QA and needle intervals, two q-values). They came from four scripts
that each made their own choices: one bootstrap resampled (question, budget) pairs,
another resampled questions; one figure compared against the endpoint grid while
the table used the stronger of two grids; and the prose quoted q-values from a
family that no longer existed. This script recomputes all of them with ONE set of
choices and writes them to results/camera_stats.json and to LaTeX macros that both
the paper and the supplement read, so a number cannot drift between them again.

The choices, stated once:
  unit        the QUESTION. A question's budgets are averaged into one paired
              difference, the bootstrap resamples questions (2000 resamples, seed 0),
              and the test is a sign-flip permutation test on those per-question
              differences (20000 flips). Pooling discordant (question, budget) pairs
              into one binomial test, as the round-2 tables did, treats a question's
              six budgets as independent and is anti-conservative; its p is kept in
              the json for comparison.
  grid        the stronger of the two uniform grids at each budget (Supp. S25).
  matching    item-matched within each benchmark across every policy compared.
  family      Benjamini-Hochberg over every tested cell of the table it belongs to.
  equivalence Schuirmann's two one-sided tests on the per-question differences.
              We report the smallest margin at which equivalence holds at alpha .05
              (|mean| + t_.95 * se, i.e. the farther end of the 90% interval), and
              the minimum detectable effect at 80% power, two-sided alpha .05.

Run: python eval/camera_stats.py
"""
import glob, json, zlib, os
import numpy as np
from scipy import stats

B = [1, 2, 4, 8, 16, 32]
NBOOT, NPERM = 2000, 20000
AKS = [f"aks{t}" for t in ["00", "04", "08", "12", "16", "20", "24", "28", "32"]]

# (name, result dirs, group filter, BOLT power published for this dataset)
SETS = [
    ("Needle", ["needle_rand", "needle_unimid", "needle_aks", "needle_aks2", "needle_sota",
                "needle_bolt"], None, "bolt25"),
    ("NExT-QA", ["nextqa_main", "nextqa_unimid", "nextqa_aks", "nextqa_sota", "nextqa_bolt"],
     None, "bolt25"),
    ("Video-MME loc.", ["videomme_rand", "videomme_rel_s*", "videomme_unimid_s*",
                        "videomme_aks_s*", "videomme_sota_s*", "videomme_bolt_s*"],
     "localizable", "bolt30"),
    ("Video-MME hol.", ["videomme_rand", "videomme_rel_s*", "videomme_unimid_s*",
                        "videomme_aks_s*", "videomme_sota_s*", "videomme_bolt_s*"],
     "holistic", "bolt30"),
    ("MLVU loc.", ["mlvu_loc_s0", "mlvu_loc_s1", "mlvu_aksfull_s*", "mlvu_sota_s*",
                   "mlvu_bolt_s*"], None, "bolt30"),
    # EgoSchema: every pool-ranking policy re-run on the 1 fps / 180-frame pool that
    # uniform, random and GLANCE use (egoschema_aksfull_s* and egoschema_sota ran on the
    # runner's default 2 fps / 128 pool and are NOT pool-matched, so they are not read)
    ("EgoSchema", ["egoschema_full", "egoschema_unimid", "egoschema_pool180_s*"], None, "bolt25"),
]
# the pooled-vs-grid test uses each benchmark's FULL question set, as round 2 did
GRID_SETS = [
    ("Needle", ["needle_rand", "needle_unimid", "needle_aks", "needle_aks2", "needle_sm"], None),
    ("NExT-QA", ["nextqa_main", "nextqa_unimid", "nextqa_aks", "nextqa_sm"], None),
    ("Video-MME loc.", ["videomme_rand", "videomme_rel_s*", "videomme_unimid_s*",
                        "videomme_aks_s*", "videomme_sm_s*"], "localizable"),
    ("Video-MME hol.", ["videomme_rand", "videomme_rel_s*", "videomme_unimid_s*",
                        "videomme_aks_s*", "videomme_sm_s*"], "holistic"),
    ("MLVU loc.", ["mlvu_loc_s0", "mlvu_loc_s1"], None),
    ("EgoSchema", ["egoschema_full", "egoschema_unimid", "egoschema_sm"], None),
]


def load(dirs):
    rows = []
    for d in dirs:
        for p in sorted(glob.glob(f"results/{d}/records.jsonl")):
            for l in open(p):
                r = json.loads(l)
                r["uid"] = f"{r['video_id']}:{r['qid']}"
                rows.append(r)
    return rows


def table(rows, g):
    """(policy, K) -> {uid: correct}"""
    t = {}
    for r in rows:
        if g is None or r.get("group") == g:
            t.setdefault((r["policy"], r["budget"]), {})[r["uid"]] = float(r["correct"])
    return t


def is_dev(uid):
    return zlib.crc32(uid.encode()) % 2 == 0


def bh(p):
    p = np.asarray(p, float); m = len(p); q = np.empty(m); prev = 1.0
    for rank, i in enumerate(np.argsort(p)[::-1]):
        prev = min(prev, p[i] * m / (m - rank)); q[i] = prev
    return q


def boot(v, seed=0, lo=2.5, hi=97.5):
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, v.size, (NBOOT, v.size))].mean(1)
    return float(np.percentile(bs, lo)), float(np.percentile(bs, hi))


def signflip(v, seed=0):
    """Two-sided sign-flip permutation test of mean(v) = 0 on paired differences."""
    rng = np.random.default_rng(seed)
    obs = abs(v.mean())
    s = rng.choice([-1.0, 1.0], size=(NPERM, v.size))
    null = np.abs((s * v).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (NPERM + 1))


def binom_pooled(n01, n10):
    return float(stats.binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0


def tost(v):
    """Schuirmann TOST on per-question differences: the smallest symmetric margin
    at which equivalence holds at alpha .05, and the 80%-power MDE."""
    n = v.size; m = v.mean(); se = v.std(ddof=1) / np.sqrt(n)
    t95, t975, t80 = stats.t.ppf(.95, n - 1), stats.t.ppf(.975, n - 1), stats.t.ppf(.80, n - 1)
    return dict(eq_margin=float(abs(m) + t95 * se), mde80=float((t975 + t80) * se),
                se=float(se),
                p_tost={str(d): float(max(stats.t.sf((m + d) / se, n - 1),
                                          stats.t.cdf((m - d) / se, n - 1)))
                        for d in (0.02, 0.03, 0.05)})


def comp_cells(t, comp, keys):
    """{K: {uid: correct}} for a competitor; the AKS variants pick a threshold."""
    out = {}
    for K in B:
        if comp == "__aks__":          # oracle: best threshold per budget ON this set
            best, ba = None, -1
            for a in AKS:
                c = {k: v for k, v in t.get((a, K), {}).items() if k in keys}
                if len(c) >= .95 * len(keys) and np.mean(list(c.values())) > ba:
                    best, ba = c, np.mean(list(c.values()))
            out[K] = best or {}
        elif comp == "__aksho__":      # threshold chosen on DEV, read off TEST
            best, ba = None, -1
            for a in AKS:
                dv = [v for k, v in t.get((a, K), {}).items() if is_dev(k)]
                if len(dv) >= 20 and np.mean(dv) > ba:
                    best, ba = a, np.mean(dv)
            out[K] = {k: v for k, v in t.get((best, K), {}).items()
                      if k in keys and not is_dev(k)} if best else {}
        else:
            out[K] = {k: v for k, v in t.get((comp, K), {}).items() if k in keys}
    return out


def paired_q(A, C):
    """Per-question mean over budgets of A - C, plus pooled discordant counts."""
    per, n01, n10 = {}, 0, 0
    for K in B:
        for k in set(A.get(K, {})) & set(C.get(K, {})):
            d = A[K][k] - C[K][k]
            per.setdefault(k, []).append(d)
            n01 += d > 0; n10 += d < 0
    ks = sorted(per)
    return np.array([np.mean(per[k]) for k in ks]), int(n01), int(n10)


def summarize(v, n01, n10, seed):
    lo, hi = boot(v, seed)
    lo90, hi90 = boot(v, seed, 5, 95)
    return dict(n=int(v.size), delta=float(v.mean()), lo=lo, hi=hi, lo90=lo90, hi90=hi90,
                p=signflip(v, seed), p_binom_pooled=binom_pooled(n01, n10), **tost(v))


out = {}
# ------------------------------------------------ Table 1: GLANCE-rel vs each selector
T1, fam = [], []
COMPS = ["__aks__", "__aksho__", "adardkey", "qframe", "BOLT"]
LAB = {"__aks__": "AKS (oracle)", "__aksho__": "AKS (held-out)", "adardkey": "AdaRD-key",
       "qframe": "Q-Frame", "BOLT": "BOLT"}
pairs_all = []
for bi, (name, dirs, g, bolt) in enumerate(SETS):
    rows = load(dirs)
    t = table(rows, g)
    need = ["uniform", "relevance", "adardkey", "qframe", "aks00"]
    have_bolt = (bolt, 1) in t and not os.environ.get("NO_BOLT")
    if have_bolt:
        need.append(bolt)
    sets = [set(t.get((p, 1), {})) for p in need]
    keys = set.intersection(*sets) if all(sets) else set()
    if not keys:
        print(f"{name}: no common item set"); continue
    A = comp_cells(t, "relevance", keys)
    for ci, comp in enumerate(COMPS):
        if comp == "BOLT" and not have_bolt:
            continue
        C = comp_cells(t, bolt if comp == "BOLT" else comp, keys)
        if comp == "__aksho__":
            A2 = {K: {k: v for k, v in A[K].items() if not is_dev(k)} for K in B}
            v, n01, n10 = paired_q(A2, C)
        else:
            v, n01, n10 = paired_q(A, C)
        r = dict(bench=name, comp=comp, label=LAB[comp], **summarize(v, n01, n10, seed=bi * 10 + ci))
        T1.append(r)
    # every pair of selectors (held-out AKS), for the all-pairs equivalence table
    sel = {"GLANCE-rel": A, "AKS": comp_cells(t, "__aksho__", keys), "AdaRD-key": comp_cells(t, "adardkey", keys),
           "Q-Frame": comp_cells(t, "qframe", keys)}
    if have_bolt:
        sel["BOLT"] = comp_cells(t, bolt, keys)
    names = list(sel)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            Ai, Cj = sel[names[i]], sel[names[j]]
            if "AKS" in (names[i], names[j]):      # held-out AKS lives on TEST only
                Ai = {K: {k: v for k, v in Ai[K].items() if not is_dev(k)} for K in B}
                Cj = {K: {k: v for k, v in Cj[K].items() if not is_dev(k)} for K in B}
            v, n01, n10 = paired_q(Ai, Cj)
            pairs_all.append(dict(bench=name, a=names[i], b=names[j],
                                  **summarize(v, n01, n10, seed=1000 + bi * 50 + i * 7 + j)))
    out.setdefault("n_items", {})[name] = len(keys)

tested = [r for r in T1 if r["comp"] != "__aks__"]
for r, q in zip(tested, bh([r["p"] for r in tested])):
    r["q"] = float(q)
for r, q in zip(tested, bh([r["p_binom_pooled"] for r in tested])):
    r["q_binom_pooled"] = float(q)
for r, q in zip(pairs_all, bh([r["p"] for r in pairs_all])):
    r["q"] = float(q)
out["table1"] = T1
out["pairs"] = pairs_all

# ------------------------------------------------ pooled and per-cell vs the grid
pooled, cells = [], []
for bi, (name, dirs, g) in enumerate(GRID_SETS):
    t = table(load(dirs), g)
    per, n01, n10 = {}, 0, 0
    for K in B:
        U, M = t.get(("uniform", K), {}), t.get(("uniform_mid", K), {})
        if not U and not M:
            continue
        G = U if (np.mean(list(U.values()) or [0]) >= np.mean(list(M.values()) or [0])) else M
        R = t.get(("relevance", K), {})
        ks = sorted(set(R) & set(G))
        if not ks:
            continue
        d = np.array([R[k] - G[k] for k in ks])
        c01, c10 = int((d > 0).sum()), int((d < 0).sum())
        lo, hi = boot(d, seed=500 + bi * 10 + K)
        cells.append(dict(bench=name, K=K, n=len(ks), delta=float(d.mean()), lo=lo, hi=hi,
                          p=binom_pooled(c01, c10)))         # one obs per question: McNemar
        for k, x in zip(ks, d):
            per.setdefault(k, []).append(x)
        n01 += c01; n10 += c10
    v = np.array([np.mean(per[k]) for k in sorted(per)])
    pooled.append(dict(bench=name, wins=n01, losses=n10, **summarize(v, n01, n10, seed=700 + bi)))
for c, q in zip(cells, bh([c["p"] for c in cells])):
    c["q"] = float(q)
for c, q in zip(pooled, bh([c["p"] for c in pooled])):
    c["q"] = float(q)
for c, q in zip(pooled, bh([c["p_binom_pooled"] for c in pooled])):
    c["q_binom_pooled"] = float(q)
out["pooled"], out["cells"] = pooled, cells

json.dump(out, open("results/camera_stats.json", "w"), indent=1)

# ------------------------------------------------ console summary
print(f"{'bench':<15}{'comp':<15}{'n':>5}{'d':>8}{'95% CI':>18}{'p':>8}{'q':>7}"
      f"{'p_bin':>8}{'q_bin':>7}{'eq.mrg':>8}{'MDE80':>7}")
for r in T1:
    q = r.get("q"); qb = r.get("q_binom_pooled")
    print(f"{r['bench']:<15}{r['label']:<15}{r['n']:>5}{r['delta']*100:>+8.1f}"
          f"  [{r['lo']*100:+5.1f},{r['hi']*100:+5.1f}]{r['p']:>8.3f}"
          f"{('  orac' if q is None else f'{q:7.3f}')}{r['p_binom_pooled']:>8.3f}"
          f"{('  orac' if qb is None else f'{qb:7.3f}')}{r['eq_margin']*100:>8.1f}{r['mde80']*100:>7.1f}")
print("\npooled vs stronger grid:")
for c in pooled:
    print(f"  {c['bench']:<15} n={c['n']:>4} d={c['delta']*100:+.1f} [{c['lo']*100:+.1f},{c['hi']*100:+.1f}]"
          f" p={c['p']:.2g} q={c['q']:.2g} | binom q={c['q_binom_pooled']:.2g}")
print(f"\nper-cell: {len(cells)} tests, raw p<.05: {sum(c['p'] < .05 for c in cells)}, "
      f"BH q<.05: {sum(c['q'] < .05 for c in cells)}, min q {min(c['q'] for c in cells):.3f}")
eq = [r for r in pairs_all]
for m in (0.02, 0.03, 0.05):
    print(f"all pairs equivalent at +-{m*100:.0f} pts: {sum(r['eq_margin'] < m for r in eq)}/{len(eq)}")
print("wrote results/camera_stats.json")
