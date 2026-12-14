"""Generate every camera-ready table and the shared number file from results/.

Reads results/camera_stats.json (eval/camera_stats.py) for the statistics and the
raw records for accuracy grids, the redraw table, distractor hardness and the
chance ratios. Writes LaTeX fragments to $GLANCE_OUT/camera_tables/ (default outputs/) and the
macro file $GLANCE_OUT/camera_numbers.tex that main_camera.tex and supplementary_camera.tex
both \\input, so a number is defined once.

Run (after eval/camera_stats.py):  python eval/camera_tables.py
"""
import glob, json, os, zlib
import numpy as np
from scipy import stats

ROOT = os.environ.get("GLANCE_OUT", "outputs")          # LaTeX fragments land here (the paper folder, when building the PDF)
TD = os.path.join(ROOT, "camera_tables")
os.makedirs(TD, exist_ok=True)
S = json.load(open("results/camera_stats.json"))
B = [1, 2, 4, 8, 16, 32]
AKS9 = [f"aks{t}" for t in ["00", "04", "08", "12", "16", "20", "24", "28", "32"]]
NUM = {}                                     # macro name -> value (text)


def load(dirs):
    rows = []
    for d in dirs:
        for p in sorted(glob.glob(f"results/{d}/records.jsonl")):
            for l in open(p):
                r = json.loads(l)
                r["uid"] = f"{r['video_id']}:{r['qid']}"
                rows.append(r)
    return rows


def is_dev(uid):
    return zlib.crc32(uid.encode()) % 2 == 0


def pts(x, d=1, sign=True):
    s = f"{x * 100:+.{d}f}" if sign else f"{x * 100:.{d}f}"
    return s.replace("-", "$-$") if "$" not in s else s


def mm(x, d=1, sign=True):
    """number in math mode, points"""
    v = x * 100
    return (f"{v:+.{d}f}" if sign else f"{v:.{d}f}").replace("-", "-")


def fq(q):
    return "--" if q is None else (f"{q:.3f}" if q >= 1e-3 else f"{q:.0e}".replace("e-0", r"{\times}10^{-") + "}")


def write(name, text):
    open(os.path.join(TD, name), "w").write(text)


# =========================================================== Table 1 (main)
COLS = [("__aks__", r"AKS$^\dagger$"), ("__aksho__", r"AKS$^\ddagger$ held-out"),
        ("adardkey", "AdaRD-key"), ("qframe", "Q-Frame"), ("BOLT", "BOLT")]
BENCH = ["Needle", "NExT-QA", "Video-MME loc.", "Video-MME hol.", "MLVU loc.", "EgoSchema"]
T1 = {(r["bench"], r["comp"]): r for r in S["table1"]}
have_bolt = any(r["comp"] == "BOLT" for r in S["table1"])
cols = [c for c in COLS if c[0] != "BOLT" or have_bolt]
# colours: AKS columns are group A (green), the other rules group B (orange); palette in main_camera.tex
grp = lambda c: "A" if c.startswith("__aks") else "B"
L = [r"\begin{tabular}{l r " + " ".join(r">{\columncolor{gl%sBody}}c" % grp(c) for c, _ in cols) + "}", r"\toprule",
     r"\multirow{2}{*}{benchmark} & \multirow{2}{*}{$n$} & \multicolumn{%d}{c}{\method-rel $-$ competitor, points, with $95\%%$ CI}\\" % len(cols),
     r"\cmidrule(lr){3-%d}" % (2 + len(cols)),
     " & & " + " & ".join(r"\multicolumn{1}{>{\columncolor{gl%sHead}}c}{%s}" % (grp(c), h) for c, h in cols) + r"\\", r"\midrule"]
for b in BENCH:
    if (b, "adardkey") not in T1:
        continue
    cells = []
    for c, _ in cols:
        r = T1.get((b, c))
        if r is None:
            cells.append("--"); continue
        star = r"$^\ast$" if r.get("q") is not None and r["q"] < .05 else ""
        cells.append(f"${r['delta']*100:+.1f}${star}\\,\\ci{{{r['lo']*100:+.1f}}}{{{r['hi']*100:+.1f}}}")
    L.append(f"{b} & ${T1[(b, 'adardkey')]['n']}$ & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("t1_sota.tex", "\n".join(L) + "\n")

tested = [r for r in S["table1"] if r["comp"] != "__aks__"]
allc = S["table1"]
NUM["TOtested"] = str(len(tested))
NUM["TOcells"] = str(len(allc))
NUM["TOzero"] = str(sum(1 for r in allc if r["lo"] <= 0 <= r["hi"]))
NUM["TOnonzero"] = str(sum(1 for r in allc if not (r["lo"] <= 0 <= r["hi"])))
NUM["TOsurv"] = str(sum(1 for r in tested if r["q"] < .05))
NUM["TOminq"] = f"{min(r['q'] for r in tested):.2f}"
wid = max(allc, key=lambda r: r["hi"] - r["lo"])
NUM["TOwidest"] = f"{(wid['hi'] - wid['lo']) / 2 * 100:.1f}"
ex = [r for r in allc if not (r["lo"] <= 0 <= r["hi"])]
NUM["TOmaxlead"] = f"{max(-r['delta'] for r in ex)*100:.1f}" if ex else "0"
NUM["TOallcomp"] = "yes" if all(r["delta"] < 0 for r in ex) else "NO"
NUM["TOcomp"] = str(sum(1 for r in ex if r["delta"] < 0))
NUM["TOours"] = str(sum(1 for r in ex if r["delta"] > 0))
NUM["TOoursmax"] = f"{max([r['delta'] for r in ex if r['delta'] > 0] or [0])*100:.1f}"
qf = T1[("Needle", "qframe")]
NUM["QFnd"] = f"{-qf['delta']*100:.1f}"; NUM["QFndp"] = f"{qf['p']:.3f}".lstrip("0")
NUM["QFndq"] = f"{qf['q']:.2f}".lstrip("0")
NUM["QFndci"] = f"[{qf['lo']*100:+.1f},{qf['hi']*100:+.1f}]"
ad = T1[("Video-MME loc.", "adardkey")]
NUM["ADvm"] = f"{-ad['delta']*100:.1f}"; NUM["ADvmq"] = f"{ad['q']:.2f}".lstrip("0")
NUM["ADvmp"] = f"{ad['p']:.3f}".lstrip("0")
# equivalence: natural long video = Video-MME loc/hol + MLVU loc
NAT = ("Video-MME loc.", "Video-MME hol.", "MLVU loc.")
nat = [r for r in tested if r["bench"] in NAT]
NUM["EQnat"] = f"{max(r['eq_margin'] for r in nat)*100:.1f}"
NUM["MDEnatlo"] = f"{min(r['mde80'] for r in nat)*100:.1f}"
NUM["MDEnathi"] = f"{max(r['mde80'] for r in nat)*100:.1f}"
NUM["MDElo"] = f"{min(r['mde80'] for r in tested)*100:.1f}"
NUM["MDEhi"] = f"{max(r['mde80'] for r in tested)*100:.1f}"
for m in (2, 3, 5):
    NUM[f"EQ{['', '', 'two', 'three', '', 'five'][m]}"] = str(sum(r["eq_margin"] < m / 100 for r in tested))
NUM["EQneedle"] = f"{max(r['eq_margin'] for r in tested if r['bench'] == 'Needle')*100:.1f}"
pairs = S["pairs"]
NUM["PRtot"] = str(len(pairs))
NUM["PRthree"] = str(sum(r["eq_margin"] < .03 for r in pairs))
NUM["PRnat"] = str(len([r for r in pairs if r["bench"] in NAT]))
NUM["PRnatthree"] = str(sum(r["eq_margin"] < .03 for r in pairs if r["bench"] in NAT))
NUM["PRsurv"] = str(sum(r["q"] < .05 for r in pairs))
NUM["PRnatmax"] = f"{max(r['eq_margin'] for r in pairs if r['bench'] in NAT)*100:.1f}"

# =========================================================== S37: per-cell table
L = [r"\begin{tabular}{llrrcccc}", r"\toprule",
     r"benchmark & competitor & $n$ & $\Delta$ & $95\%$ CI & $p$ & $q$ & equiv.\ / MDE\\", r"\midrule"]
last = None
for b in BENCH:
    rs = [r for r in S["table1"] if r["bench"] == b]
    if not rs:
        continue
    if last:
        L.append(r"\midrule")
    last = b
    for i, r in enumerate(rs):
        lab = {"__aks__": r"AKS (oracle thr)$^\dagger$", "__aksho__": "AKS (held-out thr)"}.get(r["comp"], r["label"])
        q = "--" if r.get("q") is None else f"{r['q']:.3f}"
        star = r"$^\ast$" if r.get("q") is not None and r["q"] < .05 else ""
        L.append(f"{b if i == 0 else ''} & {lab} & ${r['n']}$ & ${r['delta']*100:+.1f}$ & "
                 f"$[{r['lo']*100:+.1f},{r['hi']*100:+.1f}]$ & ${r['p']:.3f}$ & ${q}${star} & "
                 f"$\\pm{r['eq_margin']*100:.1f}$ / ${r['mde80']*100:.1f}$\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("s_sotastats.tex", "\n".join(L) + "\n")

# =========================================================== all-pairs equivalence
names = ["GLANCE-rel", "AKS", "AdaRD-key", "Q-Frame", "BOLT"]
pk = sorted({(r["a"], r["b"]) for r in pairs}, key=lambda ab: (names.index(ab[0]), names.index(ab[1])))
L = [r"\begin{tabular}{l" + "c" * len(BENCH) + "}", r"\toprule",
     "pair & " + " & ".join(b.replace("Video-MME", "VMME") for b in BENCH) + r"\\", r"\midrule"]
P = {(r["bench"], r["a"], r["b"]): r for r in pairs}
for a, b2 in pk:
    cells = []
    for bn in BENCH:
        r = P.get((bn, a, b2))
        if r is None:
            cells.append("--"); continue
        v = f"{r['eq_margin']*100:.1f}"
        cells.append(r"\textbf{" + v + "}" if r["eq_margin"] < .03 else v)
    L.append(f"{a} vs.\\ {b2} & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("s_pairs.tex", "\n".join(L) + "\n")

# =========================================================== S21 pooled, S22 cells
L = [r"\begin{tabular}{lrrrcrrc}", r"\toprule",
     r"benchmark & $n$ & wins & losses & $\Delta$ (pts) & 95\% CI & $p$ & $q_{\mathrm{BH}}$\\", r"\midrule"]
for c in S["pooled"]:
    star = r"$^\ast$" if c["q"] < .05 else ""
    L.append(f"{c['bench']} & {c['n']} & {c['wins']} & {c['losses']} & ${c['delta']*100:+.1f}$ & "
             f"$[{c['lo']*100:+.1f},{c['hi']*100:+.1f}]$ & ${fq(c['p'])}$ & ${fq(c['q'])}${star}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("s_pooled.tex", "\n".join(L) + "\n")
PO = {c["bench"]: c for c in S["pooled"]}


def setpool(tag, b):
    c = PO[b]
    NUM[tag + "pold"] = f"{c['delta']*100:+.1f}".replace("+", "")
    NUM[tag + "polci"] = f"[{c['lo']*100:+.1f},{c['hi']*100:+.1f}]"
    NUM[tag + "polq"] = fq(c["q"]).replace("{\\times}", "\\!\\times\\!")
    NUM[tag + "polp"] = fq(c["p"]).replace("{\\times}", "\\!\\times\\!")


for tag, b in (("ND", "Needle"), ("NX", "NExT-QA"), ("VL", "Video-MME loc."), ("VH", "Video-MME hol."),
               ("ML", "MLVU loc."), ("EG", "EgoSchema")):
    setpool(tag, b)
NUM["STpoolsig"] = str(sum(c["q"] < .05 for c in S["pooled"]))
NUM["STpooln"] = str(len(S["pooled"]))
NUM["STpoolsigbin"] = str(sum(c["q_binom_pooled"] < .05 for c in S["pooled"]))
# per-cell (unchanged definition, recomputed)
cells = S["cells"]
NUM["STcells"] = str(len(cells)); NUM["STraw"] = str(sum(c["p"] < .05 for c in cells))
NUM["STbh"] = str(sum(c["q"] < .05 for c in cells)); NUM["STminq"] = f"{min(c['q'] for c in cells):.3f}"
L = [r"\begin{tabular}{llrrcrr}", r"\toprule",
     r"benchmark & $K$ & $n$ & $\Delta$ (pts) & 95\% CI & raw $p$ & $q_{\mathrm{BH}}$\\", r"\midrule"]
last = None
for c in cells:
    if last is not None and c["bench"] != last:
        L.append(r"\midrule")
    L.append(f"{c['bench'] if c['bench'] != last else ''} & {c['K']} & {c['n']} & ${c['delta']*100:+.1f}$ & "
             f"$[{c['lo']*100:+.1f},{c['hi']*100:+.1f}]$ & ${fq(c['p'])}$ & ${fq(c['q'])}$\\\\")
    last = c["bench"]
L += [r"\bottomrule", r"\end{tabular}"]
write("s_cells.tex", "\n".join(L) + "\n")

# =========================================================== redraw (Table 2)
def redraw_draw(dirs):
    R = load(dirs)
    cov = {}
    for r in R:
        if r["budget"] == 1:
            cov.setdefault(r["policy"], set()).add(r["uid"])
    need = [p for p in ("uniform", "relevance", "qframe", "adardkey", "aks00") if p in cov]
    keys = set.intersection(*[cov[p] for p in need])
    if "bolt25" in cov:
        keys &= cov["bolt25"]

    def pooled(p, split):
        v = [r["correct"] for r in R if r["policy"] == p and r["uid"] in keys
             and (is_dev(r["uid"]) == (split == "dev"))]
        return float(np.mean(v)) if v else np.nan
    aks = [a for a in AKS9 if a in cov]
    aks_dev = max(aks, key=lambda a: pooled(a, "dev"))
    grid = max(("uniform", "uniform_mid"), key=lambda p: pooled(p, "dev") if p in cov else -1)
    out = {"Q-Frame": pooled("qframe", "test"), "AKS": pooled(aks_dev, "test"),
           "AdaRD-key": pooled("adardkey", "test"), r"\method-rel": pooled("relevance", "test")}
    if "bolt25" in cov:
        out["BOLT"] = pooled("bolt25", "test")
    n = len([k for k in keys if not is_dev(k)])
    return out, pooled(grid, "test"), n


d1, u1, n1 = redraw_draw(["needle_rand", "needle_unimid", "needle_aks", "needle_aks2", "needle_sota", "needle_bolt"])
d2, u2, n2 = redraw_draw(["fresh_base", "fresh_aks_a", "fresh_aks_b", "fresh_bolt"])
pol = [p for p in d1 if p in d2]


def ranks(d):
    v = sorted({round(d[p], 6) for p in pol}, reverse=True)
    return {p: 1 + sum(1 for q in pol if round(d[q], 6) > round(d[p], 6)) for p in pol}


r1, r2 = ranks(d1), ranks(d2)
order = sorted(pol, key=lambda p: (r1[p], p))
L = [r"\begin{tabular}{l>{\columncolor{glABody}}c>{\columncolor{glABody}}c>{\columncolor{glBBody}}c>{\columncolor{glBBody}}c}", r"\toprule",
     r"& \multicolumn{2}{>{\columncolor{glAHead}}c}{accuracy} & \multicolumn{2}{>{\columncolor{glBHead}}c}{rank}\\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"policy & draw 1 & draw 2 & draw 1 & draw 2\\", r"\midrule"]
for p in order:
    tie = lambda r, d: f"{r[p]}=" if sum(1 for q in pol if r[q] == r[p]) > 1 else f"{r[p]}"
    ours = r"\rowcolor{glOurs}" if p == r"\method-rel" else ""
    L.append(f"{ours}{p} & ${d1[p]:.3f}$ & ${d2[p]:.3f}$ & {tie(r1, d1)} & {tie(r2, d2)}\\\\")
L += [r"\midrule", f"uniform grid & ${u1:.3f}$ & ${u2:.3f}$ & \\multicolumn{{2}}{{>{{\\columncolor{{glBBody}}}}c}}{{last on both}}\\\\",
      r"\bottomrule", r"\end{tabular}"]
write("t_redraw.tex", "\n".join(L) + "\n")
json.dump(dict(d1=d1, d2=d2, u1=u1, u2=u2, n1=n1, n2=n2), open("results/camera_redraw.json", "w"), indent=1)
rho = stats.spearmanr([d1[p] for p in pol], [d2[p] for p in pol]).correlation
gaps = [d1[p] - u1 for p in pol] + [d2[p] - u2 for p in pol]
NUM["RDrho"] = f"{rho:+.2f}".replace("+", "")
four = [p_ for p_ in pol if p_ != "BOLT"]
rho4 = stats.spearmanr([d1[p_] for p_ in four], [d2[p_] for p_ in four]).correlation
NUM["RDrhofour"] = f"{rho4:+.2f}".replace("+", "").replace("-", "{-}")
NUM["RDglone"] = str(r1[r"\method-rel"]); NUM["RDgltwo"] = str(r2[r"\method-rel"])
NUM["RDgapLo"] = f"{min(gaps)*100:.1f}"; NUM["RDgapHi"] = f"{max(gaps)*100:.1f}"
NUM["RDspread"] = f"{max(max(d1[p] for p in pol) - min(d1[p] for p in pol), max(d2[p] for p in pol) - min(d2[p] for p in pol))*100:.1f}"
NUM["RDnone"] = str(n1); NUM["RDntwo"] = str(n2)
_f = [p_ for p_ in pol if p_ != "BOLT"]
NUM["RDspreadfour"] = f"{max(max(d1[p_] for p_ in _f) - min(d1[p_] for p_ in _f), max(d2[p_] for p_ in _f) - min(d2[p_] for p_ in _f))*100:.1f}"
NUM["RDnsel"] = str(len(pol))

# =========================================================== chance ratios (needle)
ND = load(["needle_rand", "needle_unimid", "needle_aks", "needle_aks2", "needle_sota", "needle_bolt"])


def chance_ratio(R, p, K):
    """recall over the chance rate of the frames the policy actually ENCODED:
    Q-Frame encodes ~1.25K frames, and K/T would flatter it."""
    rr = [r for r in R if r["policy"] == p and r["budget"] == K]
    if not rr:
        return np.nan
    rec = np.mean([r["needle_recall"] for r in rr])
    ch = np.mean([len(set(r["sel_idx"])) / r["pool_T"] for r in rr])
    return rec / ch


SELS = {"relevance": r"\method-rel", "aks00": "AKS", "adardkey": "AdaRD-key", "qframe": "Q-Frame", "bolt25": "BOLT"}
rat = {p: [chance_ratio(ND, p, K) for K in B] for p in SELS if any(r["policy"] == p for r in ND)}
fam = [x for v in rat.values() for x in v if not np.isnan(x)]
NUM["FAMlo"] = f"{min(fam):.1f}"; NUM["FAMhi"] = f"{max(fam):.1f}"
NUM["NDrecalllo"] = f"{min(rat['relevance']):.1f}"; NUM["NDrecallhi"] = f"{max(rat['relevance']):.1f}"
qk = [r for r in ND if r["policy"] == "qframe" and r["budget"] == 1]
NUM["QFrawone"] = f"{np.mean([r['needle_recall'] for r in qk]) / (1 / 216):.1f}"
unir = [chance_ratio(ND, "uniform", K) for K in B]; rndr = [chance_ratio(ND, "random0", K) for K in B]
NUM["UNIlo"] = f"{min(unir):.1f}"; NUM["UNIhi"] = f"{max(unir):.1f}"
NUM["RNDlo"] = f"{min(rndr):.1f}"; NUM["RNDhi"] = f"{max(rndr):.1f}"

# =========================================================== distractor hardness
HD = {"random": ["needle_rand", "needle_unimid", "needle_aks", "needle_aks2", "needle_sota", "needle_bolt"],
      "similar": ["needle_similar", "needle_similar_sota"], "hardq": ["needle_hardq", "needle_hardq_sota"]}
HP = [("relevance", r"\method-rel"), ("aks00", "AKS"), ("adardkey", "AdaRD-key"), ("qframe", "Q-Frame"), ("bolt25", "BOLT")]
L = [r"\begin{tabular}{llcccccccc}", r"\toprule",
     r"distractors & policy & \multicolumn{6}{c}{recall $\div$ chance at $K=$} & acc. & $\Delta$ vs grid\\",
     r"\cmidrule(lr){3-8}", r" & & 1 & 2 & 4 & 8 & 16 & 32 & (pooled) & (pts)\\", r"\midrule"]
below = {}
for mode, dirs in HD.items():
    R = load(dirs)
    if not R:
        continue
    cov = {}
    for r in R:
        if r["budget"] == 1:
            cov.setdefault(r["policy"], set()).add(r["uid"])
    keys = set.intersection(*[cov[p] for p in cov if p in ("uniform", "relevance")])

    def acc(p):
        v = [r["correct"] for r in R if r["policy"] == p and r["uid"] in keys]
        return float(np.mean(v)) if v else np.nan
    def accK(p, K):
        v = [r["correct"] for r in R if r["policy"] == p and r["uid"] in keys and r["budget"] == K]
        return float(np.mean(v)) if v else -1.0
    # the stronger grid PER BUDGET, as in every other table
    grid_acc = float(np.mean([max(accK("uniform", K), accK("uniform_mid", K)) for K in B]))
    first = True
    for p, lab in HP:
        if p not in cov:
            continue
        rr = [chance_ratio([r for r in R if r["uid"] in keys], p, K) for K in B]
        if mode == "hardq":
            below[lab] = rr
        L.append(f"{mode.replace('hardq', 'question-hard') if first else ''} & {lab} & " +
                 " & ".join(f"{x:.1f}" for x in rr) + f" & ${acc(p):.3f}$ & ${(acc(p) - grid_acc)*100:+.1f}$\\\\")
        first = False
    L.append(f" & uniform grid & \\multicolumn{{6}}{{c}}{{on the chance line}} & ${grid_acc:.3f}$ & --\\\\")
    L.append(r"\midrule")
L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
write("s_hard.tex", "\n".join(L) + "\n")
if below:
    allb = [x for v in below.values() for x in v]
    NUM["HQlo"] = f"{min(allb):.2f}"; NUM["HQhi"] = f"{max(allb):.2f}"
    NUM["HQnsel"] = str(len(below))
    NUM["HQnbelow"] = str(sum(1 for v in below.values() if max(v) < 1.0))

# =========================================================== S23 full grid + natural table
GRID = [("Needle", ["needle_rand", "needle_unimid", "needle_aks", "needle_aks2", "needle_sota", "needle_bolt"], None, "bolt25"),
        ("NExT-QA", ["nextqa_main", "nextqa_unimid", "nextqa_aks", "nextqa_sota", "nextqa_bolt"], None, "bolt25"),
        ("Video-MME loc.", ["videomme_rand", "videomme_rel_s*", "videomme_unimid_s*", "videomme_aks_s*",
                            "videomme_sota_s*", "videomme_bolt_s*"], "localizable", "bolt30"),
        ("Video-MME hol.", ["videomme_rand", "videomme_rel_s*", "videomme_unimid_s*", "videomme_aks_s*",
                            "videomme_sota_s*", "videomme_bolt_s*"], "holistic", "bolt30"),
        ("MLVU loc.", ["mlvu_loc_s0", "mlvu_loc_s1", "mlvu_aksfull_s*", "mlvu_sota_s*", "mlvu_bolt_s*"], None, "bolt30"),
        ("EgoSchema", ["egoschema_full", "egoschema_unimid", "egoschema_pool180_s*"], None, "bolt25")]


def grid_acc(name, dirs, g, bolt):
    R = [r for r in load(dirs) if g is None or r.get("group") == g]
    t = {}
    for r in R:
        t.setdefault((r["policy"], r["budget"]), {})[r["uid"]] = float(r["correct"])
    need = ["uniform", "relevance", "adardkey", "qframe", "aks00"] + ([bolt] if (bolt, 1) in t else [])
    sets = [set(t.get((p, 1), {})) for p in need]
    keys = set.intersection(*sets) if all(sets) else set()
    Ks = [K for K in B if ("relevance", K) in t]
    acc = lambda p, K: float(np.mean([t[(p, K)][k] for k in keys if k in t.get((p, K), {})])) \
        if t.get((p, K)) and any(k in t[(p, K)] for k in keys) else np.nan
    out = {}
    out["uniform grid"] = [max(acc("uniform", K), acc("uniform_mid", K) if ("uniform_mid", K) in t else -1) for K in Ks]
    out[r"\method-rel"] = [acc("relevance", K) for K in Ks]
    if ("relevance_div", 1) in t:
        out[r"\method-rel+div"] = [acc("relevance_div", K) for K in Ks]
    out[r"AKS$^\dagger$"] = [max(acc(a, K) for a in AKS9 if (a, K) in t) for K in Ks]
    out["AdaRD-key"] = [acc("adardkey", K) for K in Ks]
    out["Q-Frame"] = [acc("qframe", K) for K in Ks]
    if (bolt, 1) in t:
        out["BOLT"] = [acc(bolt, K) for K in Ks]
        other = "bolt30" if bolt == "bolt25" else "bolt25"
        if (other, 1) in t:
            out["_alpha"] = (bolt, np.nanmean(out["BOLT"]), other, np.nanmean([acc(other, K) for K in Ks]))
    return out, Ks, len(keys)


L = [r"\begin{tabular}{llcccccc}", r"\toprule", r"benchmark & policy & $K{=}1$ & $2$ & $4$ & $8$ & $16$ & $32$\\", r"\midrule"]
ALPHA = []
NAT = None
for name, dirs, g, bolt in GRID:
    out, Ks, n = grid_acc(name, dirs, g, bolt)
    if "_alpha" in out:
        ALPHA.append((name, n) + out.pop("_alpha"))
    if name == "Video-MME loc.":
        NAT = (out, Ks, n)
    if name == "NExT-QA":
        NUM["NXnm"] = str(n)
    if name == "Needle":
        NUM["SELbest"] = f"{max(max(v) for k, v in out.items() if k not in ('uniform grid',)):.3f}".lstrip("0")
    best = [max(v[i] for v in out.values()) for i in range(len(Ks))]
    first = True
    for pol_, v in out.items():
        cells = [(r"\best{" + f"{x:.3f}".lstrip("0") + "}") if abs(x - best[i]) < 1e-9 else f"{x:.3f}".lstrip("0") for i, x in enumerate(v)]
        cells += ["--"] * (6 - len(cells))
        L.append(f"{name + f' ($n{{=}}{n}$)' if first else ''} & {pol_} & " + " & ".join(cells) + r"\\")
        first = False
    L.append(r"\midrule")
L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
write("s_sotafull.tex", "\n".join(L) + "\n")
if ALPHA:
    L = [r"\begin{tabular}{lrcc}", r"\toprule", r"benchmark & $n$ & published $\alpha$ & other $\alpha$\\", r"\midrule"]
    for name, n, b1, a1, b2, a2 in ALPHA:
        L.append(f"{name} & {n} & ${a1:.3f}$ ($\\alpha{{=}}{int(b1[4:])/10:g}$) & ${a2:.3f}$ ($\\alpha{{=}}{int(b2[4:])/10:g}$)\\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("s_bolt_alpha.tex", "\n".join(L) + "\n")
    NUM["BOLTalphamax"] = f"{max(abs(a1 - a2) for _, _, _, a1, _, a2 in ALPHA)*100:.1f}"

# natural-video table: Video-MME loc accuracy at K=1,4,16 + directly timed seconds
if NAT:
    out, Ks, n = NAT
    NUM["VMlocNm"] = str(n)
    if "BOLT" in out:
        NUM["VMboltOne"] = f"{out['BOLT'][0]:.3f}".lstrip("0")
    show = [1, 4, 16]
    ix = [Ks.index(k) for k in show]
    L = [r"\begin{tabular}{lccc}", r"\toprule", r"Video-MME loc. & $K{=}1$ & $K{=}4$ & $K{=}16$\\", r"\midrule",
         r"\rowcolor{glAHead}\multicolumn{4}{l}{\emph{accuracy}}\\"]
    for pol_, v in out.items():
        if pol_ == r"\method-rel+div":
            continue
        ours = r"\rowcolor{glOurs}" if pol_ == r"\method-rel" else ""
        L.append(f"{ours}{pol_} & " + " & ".join(f"{v[i]:.3f}".lstrip("0") for i in ix) + r"\\")
    if os.path.exists("results/e2e_timing/e2e.json"):
        E = json.load(open("results/e2e_timing/e2e.json"))["rows"]
        em = lambda K, k: float(np.mean([r[k] for r in E if r["dataset"] == "videomme" and r["K"] == K and k in r] or [np.nan]))
        L += [r"\midrule", r"\rowcolor{glBHead}\multicolumn{4}{l}{\emph{seconds per question, whole pipeline}}\\",
              "uniform grid & " + " & ".join(f"{np.nanmin([em(K, 'e2e_uni_seq_ms'), em(K, 'e2e_uni_seek_ms')])/1000:.2f}" for K in show) + r"\\",
              "any selector & " + " & ".join(f"{em(K, 'e2e_sel_ms')/1000:.2f}" for K in show) + r"\\"]
    L += [r"\bottomrule", r"\end{tabular}"]
    write("t_natural.tex", "\n".join(L) + "\n")

# old macro names that the round-2 prose used, now pointing at the recomputed values
ALIAS = {"NDpoold": "NDpold", "NDpoolci": "NDpolci", "NDpoolq": "NDpolq", "MLpoold": "MLpold",
         "MLpoolci": "MLpolci", "MLpoolq": "MLpolq", "VMlocq": "VLpolq", "VMholq": "VHpolq",
         "NXpoold": "NXpold", "NXpoolq": "NXpolq", "EGpoold": "EGpold", "EGpoolq": "EGpolq"}
for old, new in ALIAS.items():
    if new in NUM:
        NUM[old] = NUM[new]
# end-to-end timing (scripts/measure_e2e.py), when it has been run
E2E = "results/e2e_timing/e2e.json"
if os.path.exists(E2E):
    E = json.load(open(E2E))["rows"]
    def em(ds, K, key):
        v = [r[key] for r in E if r["dataset"] == ds and r["K"] == K and key in r]
        return float(np.mean(v)) if v else np.nan
    def uni(ds, K):
        return float(np.nanmin([em(ds, K, "e2e_uni_seq_ms"), em(ds, K, "e2e_uni_seek_ms")]))
    NUM["EEnn"] = str(len({r["q"] for r in E if r["dataset"] == "needle"}))
    NUM["EEnv"] = str(len({r["q"] for r in E if r["dataset"] == "videomme"}))
    NUM["EEselTwo"] = f"{em('needle', 2, 'e2e_sel_ms')/1000:.2f}"
    NUM["EEuniTwo"] = f"{uni('needle', 2)/1000:.2f}"
    NUM["EEuniSixteen"] = f"{uni('needle', 16)/1000:.2f}"
    NUM["PXcost"] = f"{em('needle', 2, 'e2e_sel_ms') / uni('needle', 16):.1f}"
    NUM["DCeeneedle"] = NUM["PXcost"]
    NUM["EEdecshare"] = f"{em('needle', 2, 'pool_dec_ms') / em('needle', 2, 'e2e_sel_ms') * 100:.0f}"
    NUM["DCshare"] = NUM["EEdecshare"]
    dev = []
    for ds in ("needle", "videomme"):
        for K in B:
            s_ = em(ds, K, "pool_dec_ms") + em(ds, K, "fe_ms") + em(ds, K, "vlm_sel_ms")
            dev.append(abs(em(ds, K, "e2e_sel_ms") / s_ - 1))
    NUM["EEagree"] = f"{max(dev)*100:.0f}"
    NUM["EEvmselOne"] = f"{em('videomme', 1, 'e2e_sel_ms')/1000:.1f}"
    NUM["EEvmuniOne"] = f"{uni('videomme', 1)/1000:.2f}"
    # supplement table: direct end-to-end vs the sum of separately timed components
    L = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"stream & pipeline & $K{=}1$ & $2$ & $4$ & $8$ & $16$ & $32$\\", r"\midrule"]
    for ds, lab in (("needle", "needle"), ("videomme", "Video-MME")):
        for kind in ("sel", "uni"):
            if kind == "sel":
                d = [em(ds, K, "e2e_sel_ms") for K in B]
                sm = [em(ds, K, "pool_dec_ms") + em(ds, K, "fe_ms") + em(ds, K, "vlm_sel_ms") for K in B]
                nm = "selector"
            else:
                st = min([m_ for m_ in ("seq", "seek") if not np.isnan(em(ds, 1, f"e2e_uni_{m_}_ms"))],
                         key=lambda m_: np.nanmean([em(ds, K, f"e2e_uni_{m_}_ms") for K in B]))
                d = [em(ds, K, f"e2e_uni_{st}_ms") for K in B]
                sm = [em(ds, K, f"grid_dec_{st}_ms") + em(ds, K, "vlm_uni_ms") for K in B]
                nm = "grid (" + ("sequential" if st == "seq" else "seek") + ")"
            L.append(f"{lab if kind == 'sel' else ''} & {nm}, direct & " + " & ".join(f"{x/1000:.2f}" for x in d) + r"\\")
            L.append(f" & {nm}, sum & " + " & ".join(f"{x/1000:.2f}" for x in sm) + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}",
          r"\caption{\textbf{Direct end-to-end time vs.\ the sum of its components} (seconds per "
          r"question, mean over the questions timed). ``direct'' times the whole pipeline in one go; ``sum'' "
          r"adds decode, front-end and VLM, each timed alone in the same loop. The grid uses whichever decode "
          r"strategy is cheaper on that benchmark; both decode the reference frames back to a keyframe.}",
          r"\label{tab:e2e}", r"\end{table*}"]
    write("s_e2e.tex", "\n".join(L) + "\n")
    NUM["EEtputratio"] = f"{em('needle', 1, 'e2e_sel_ms') / uni('needle', 1):.0f}"
    NUM["EEqpsUni"] = f"{1000 / uni('needle', 1):.1f}"; NUM["EEqpsSel"] = f"{1000 / em('needle', 1, 'e2e_sel_ms'):.2f}"

# =========================================================== write the number file
NUM["PXn"] = "150"   # needle streams per draw; used by both documents
NUM.setdefault("NSEL", "five" if have_bolt else "four")
NUM.setdefault("NSELn", "5" if have_bolt else "4")
with open(os.path.join(ROOT, "camera_numbers.tex"), "w") as f:
    f.write("% generated by eval/camera_tables.py from results/camera_stats.json -- do not edit\n")
    for k in sorted(NUM):
        f.write(f"\\def\\{k}{{{NUM[k]}}}\n")
print(f"wrote {len(os.listdir(TD))} tables and {len(NUM)} numbers")
for k in sorted(NUM):
    print(f"  {k} = {NUM[k]}")
