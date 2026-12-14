"""Camera-ready figures, all from the result logs (round-2 reviews + audit).

  fig_cost_camera.png  Fig. 3: needle accuracy vs wall-clock time of the WHOLE
                       pipeline, timed directly (results/e2e_timing), five selectors.
  fig4_camera.png      Fig. 4: (a) NExT-QA against the STRONGER grid, as every table
                       uses; (b) needle-recall divided by the chance rate of the
                       frames each policy actually encodes (Q-Frame encodes > K).
  fig_axes_camera.png  Supp. two-axes figure: token axis, timed axis, and the redraw
                       with AKS's threshold chosen on DEV (the old panel took the
                       best threshold on the test half itself).

Run after eval/camera_stats.py and eval/camera_tables.py:
  python scripts/make_camera_figs.py
"""
import glob, json, os, zlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.environ.get("GLANCE_OUT", "outputs"), "figs")
os.makedirs(OUT, exist_ok=True)


def _rgb(path):
    """Drop the PNG alpha channel (matplotlib writes RGBA, fully opaque here). An alpha
    channel becomes a soft mask, i.e. transparency, in the PDF, which IEEE PDF eXpress
    validation may reject."""
    from PIL import Image
    im = Image.open(path)
    if im.mode != "RGB":
        dpi = im.info.get("dpi", (400, 400))
        im.convert("RGB").save(path, dpi=dpi, optimize=True)
B = [1, 2, 4, 8, 16, 32]
AKS9 = [f"aks{t}" for t in ["00", "04", "08", "12", "16", "20", "24", "28", "32"]]
STYLE = {"uniform": ("uniform grid", "#555555", "o", "--"),
         "random": ("random", "#8c8c8c", "v", ":"),
         "relevance": ("GLANCE-rel", "#1f77b4", "s", "-"),
         "__aks__": ("AKS", "#d62728", "^", "-"),
         "adardkey": ("AdaRD-key", "#2ca02c", "D", "-"),
         "qframe": ("Q-Frame", "#9467bd", "P", "-"),
         "bolt25": ("BOLT", "#ff7f0e", "X", "-")}
SEL = ["relevance", "__aks__", "adardkey", "qframe", "bolt25"]
plt.rcParams.update({"font.size": 7.2, "font.family": "DejaVu Sans", "axes.linewidth": .7,
                     "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "text.color": "black",
                     "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def load(dirs):
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(f"results/{d}/records.jsonl")):
            for l in open(f):
                r = json.loads(l); r["uid"] = f"{r['video_id']}:{r['qid']}"; rows.append(r)
    return rows


def matched(rows, extra=()):
    cov = {}
    for r in rows:
        if r["budget"] == 1:
            cov.setdefault(r["policy"], set()).add(r["uid"])
    need = [p for p in ["uniform", "relevance", "qframe", "adardkey", "aks00", "bolt25", *extra] if p in cov]
    return set.intersection(*[cov[p] for p in need])


def agg(rows, keys, pol, K, field="correct"):
    if pol == "__aks__":
        return max(agg(rows, keys, a, K, field) for a in AKS9 if any(r["policy"] == a for r in rows))
    if pol == "uniform":                      # the stronger of the two grids, as in every table
        return max(agg(rows, keys, "uniform_", K, field), agg(rows, keys, "uniform_mid", K, field))
    names = {"uniform_": ["uniform"], "random": [f"random{i}" for i in range(5)] + ["random"]}.get(pol, [pol])
    v = [r[field] for r in rows if r["policy"] in names and r["budget"] == K and r["uid"] in keys]
    return float(np.mean(v)) if v else np.nan


def ratio(rows, keys, pol, K):
    names = AKS9[:1] if pol == "__aks__" else ({"random": ["random0"]}.get(pol, [pol]))
    rr = [r for r in rows if r["policy"] in names and r["budget"] == K and r["uid"] in keys]
    if not rr:
        return np.nan
    return np.mean([r["needle_recall"] for r in rr]) / np.mean([len(set(r["sel_idx"])) / r["pool_T"] for r in rr])


ND = load(["needle_rand", "needle_unimid", "needle_aks", "needle_aks2", "needle_sota", "needle_bolt"])
KND = matched(ND)

# ---- timing: direct end-to-end if measured, else the component sum (flagged)
E2E = "results/e2e_timing/e2e.json"
if os.path.exists(E2E):
    E = json.load(open(E2E))["rows"]
    em = lambda K, k: float(np.mean([r[k] for r in E if r["dataset"] == "needle" and r["K"] == K and k in r] or [np.nan]))
    t_uni = {K: np.nanmin([em(K, "e2e_uni_seq_ms"), em(K, "e2e_uni_seek_ms")]) / 1000 for K in B}
    t_sel = {K: em(K, "e2e_sel_ms") / 1000 for K in B}
    TLAB = "wall-clock per question, whole pipeline (s)"
else:
    print("WARNING: no direct timing yet, using the component sum")
    DC = json.load(open("results/decode_cost/decode_cost.json")); NS, GPU = DC["needle_stream"], DC["gpu"]
    FE = GPU["clip_pool_ms"]["216"] + GPU["clip_text_ms"]
    t_uni = {K: (NS[f"k{K}_ms"] + GPU["vlm_ms"][str(K)]) / 1000 for K in B}
    t_sel = {K: (NS["pool_ms"] + FE + GPU["vlm_ms"][str(K)]) / 1000 for K in B}
    TLAB = "component-sum time per question (s)"


def plot_line(ax, xs, ys, pol):
    lab, c, mk, ls = STYLE[pol]
    ax.plot(xs, ys, ls, color=c, marker=mk, ms=3.4, lw=1.3, label=lab,
            mfc="white" if pol in ("uniform", "random") else c, mew=1.0, zorder=4)


# =================================================================== Fig. 3
fig, ax = plt.subplots(figsize=(3.32, 2.32))
acc = {p: [agg(ND, KND, p, K) for K in B] for p in ["uniform", "random"] + SEL}
lo = min(min(acc[p]) for p in SEL); hi = max(max(acc[p]) for p in SEL)
xs = [t_sel[K] for K in B]
FAM = "#2b6cb0"
ax.fill_betweenx([lo, hi], min(xs), max(xs), color=FAM, alpha=.26, lw=0, zorder=2)
ax.plot([min(xs), max(xs)], [hi, hi], color=FAM, lw=.9); ax.plot([min(xs), max(xs)], [lo, lo], color=FAM, lw=.9)
ax.plot([], [], color=FAM, lw=5, alpha=.5, label=f"the {len(SEL)} selectors")
for p in ("uniform", "random"):
    plot_line(ax, [t_uni[K] for K in B], acc[p], p)
ax.set_xscale("log"); ax.set_xlim(right=max(xs) * 1.6); ax.set_ylim(top=hi + .035)
ax.set_xlabel(TLAB, fontsize=7.0); ax.set_ylabel("needle accuracy", fontsize=7.0)
ax.grid(alpha=.25, lw=.4)
ax.legend(frameon=False, fontsize=6.4, loc="lower right", handlelength=1.8, borderpad=.15, labelspacing=.3)
ax.annotate("every selector decodes\nall $T$ to rank $T$", xy=(min(xs) * .93, (lo + hi) / 2),
            xytext=(min(xs) / 7, hi - .01), fontsize=6.4, color=FAM, ha="center", va="center",
            arrowprops=dict(arrowstyle="->", color=FAM, lw=.75, connectionstyle="arc3,rad=-0.2"))
fig.tight_layout(pad=0.3)
fig.savefig(f"{OUT}/fig_cost_camera.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
_rgb(f"{OUT}/fig_cost_camera.png")
plt.close(fig)
print(f"fig3: selectors {min(xs):.2f}-{max(xs):.2f}s, grid {min(t_uni.values()):.2f}-{max(t_uni.values()):.2f}s, "
      f"family acc {lo:.3f}-{hi:.3f}, grid best {max(acc['uniform']):.3f}")

# =================================================================== Fig. 4
NX = load(["nextqa_main", "nextqa_rand", "nextqa_sota", "nextqa_aks", "nextqa_unimid", "nextqa_bolt"])
KNX = matched(NX, ["random0"])
BN = [1, 2, 4, 8, 16]
fig, ax = plt.subplots(1, 2, figsize=(6.95, 2.05))
uids = sorted(KNX); rng = np.random.default_rng(0)
lo_, hi_ = [], []
for K in BN:
    grid = "uniform" if agg(NX, KNX, "uniform_", K) >= agg(NX, KNX, "uniform_mid", K) else "uniform_mid"
    d = {r["uid"]: r["correct"] for r in NX if r["policy"] == grid and r["budget"] == K and r["uid"] in KNX}
    v = np.array([d[u] for u in uids if u in d])
    bs = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
    lo_.append(np.percentile(bs, 2.5)); hi_.append(np.percentile(bs, 97.5))
tok = lambda p: [np.mean([r["vision_tokens"] for r in NX if r["budget"] == K and r["uid"] in KNX and
                          r["policy"] in ({"__aks__": AKS9, "uniform": ["uniform"],
                                           "random": ["random0", "random1", "random2"]}.get(p, [p]))]) for K in BN]
ax[0].fill_between(tok("uniform"), lo_, hi_, color="#6e6e6e", alpha=.13, lw=0, zorder=1)
for p in ["uniform", "random"] + SEL:
    plot_line(ax[0], tok(p), [agg(NX, KNX, p, K) for K in BN], p)
ax[0].set_xscale("log"); ax[0].grid(alpha=.25, lw=.4)
ax[0].set_xlabel("encoded vision tokens per question"); ax[0].set_ylabel("NExT-QA accuracy")
ax[0].set_title("(a) where selection does not pay", fontsize=7.4, pad=3)
ax[0].legend(frameon=False, fontsize=5.8, ncol=2, loc="lower right", handlelength=1.6,
             columnspacing=.7, borderpad=.15, labelspacing=.22)
ax[0].text(.03, .965, "shaded: 95% bootstrap band on the uniform grid", transform=ax[0].transAxes,
           fontsize=6.2, color="black", va="top")
rat = {p: [ratio(ND, KND, p, K) for K in B] for p in ["uniform", "random"] + SEL}
blo = [np.nanmin([rat[p][i] for p in SEL]) for i in range(len(B))]
bhi = [np.nanmax([rat[p][i] for p in SEL]) for i in range(len(B))]
ax[1].fill_between(B, blo, bhi, color=FAM, alpha=.28, lw=0, zorder=2, label=f"the {len(SEL)} selectors")
ax[1].plot(B, blo, "-", color=FAM, lw=.9); ax[1].plot(B, bhi, "-", color=FAM, lw=.9)
ax[1].axhline(1.0, color="black", lw=1.1, zorder=3, label="chance")
for p in ("uniform", "random"):
    plot_line(ax[1], B, rat[p], p)
ax[1].set_xscale("log", base=2); ax[1].set_xticks(B); ax[1].set_xticklabels([str(b) for b in B])
ax[1].set_ylim(0, max(bhi) * 1.42); ax[1].grid(alpha=.25, lw=.4)
ax[1].set_xlabel("frame budget $K$"); ax[1].set_ylabel("needle-recall $\\div$ chance")
ax[1].set_title("(b) localization, read against chance", fontsize=7.4, pad=3)
ax[1].legend(frameon=False, fontsize=6.0, loc="upper center", ncol=4, handlelength=1.6,
             columnspacing=.9, borderpad=.15)
fig.tight_layout(pad=0.35, w_pad=1.1)
fig.savefig(f"{OUT}/fig4_camera.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
_rgb(f"{OUT}/fig4_camera.png")
plt.close(fig)
print(f"fig4: NExT-QA n={len(KNX)}; needle band {min(blo):.1f}-{max(bhi):.1f}x chance; "
      f"uniform {np.nanmin(rat['uniform']):.1f}-{np.nanmax(rat['uniform']):.1f}, random "
      f"{np.nanmin(rat['random']):.1f}-{np.nanmax(rat['random']):.1f}")

# =================================================================== Supp two-axes figure
RD = json.load(open("results/camera_redraw.json"))
fig, ax = plt.subplots(1, 3, figsize=(6.95, 2.15), gridspec_kw={"width_ratios": [1, 1, 1.05]})
tokn = lambda p: [np.mean([r["vision_tokens"] for r in ND if r["budget"] == K and r["uid"] in KND and
                           r["policy"] in ({"__aks__": AKS9, "uniform": ["uniform"],
                                            "random": ["random0", "random1", "random2"]}.get(p, [p]))]) for K in B]
for p in ["uniform", "random"] + SEL:
    plot_line(ax[0], tokn(p), acc[p], p)
    plot_line(ax[1], [t_uni[K] for K in B] if p in ("uniform", "random") else [t_sel[K] for K in B], acc[p], p)
for a_ in ax[:2]:
    a_.set_xscale("log"); a_.grid(alpha=.25, lw=.4); a_.set_ylim(.38, .80)
ax[0].set_ylabel("needle accuracy"); ax[1].set_yticklabels([])
ax[0].set_xlabel("encoded vision tokens"); ax[1].set_xlabel(TLAB.replace(" per question", ""), fontsize=6.6)
ax[0].set_title("(a) the axis that is reported", fontsize=7.4, pad=3)
ax[1].set_title("(b) the axis a deployment pays", fontsize=7.4, pad=3)
ax[0].legend(frameon=False, fontsize=5.4, ncol=3, loc="lower right", handlelength=1.5,
             columnspacing=.6, borderpad=.1, labelspacing=.15)
LAB = {"Q-Frame": "qframe", "AKS": "__aks__", "AdaRD-key": "adardkey", "\\method-rel": "relevance", "BOLT": "bolt25"}
pol = [p for p in RD["d1"] if p in RD["d2"]]
order1 = sorted(pol, key=lambda p: -RD["d1"][p]); order2 = sorted(pol, key=lambda p: -RD["d2"][p])


def spread(vals, gap=0.018):
    idx = sorted(range(len(vals)), key=lambda i: vals[i]); out = list(vals)
    for a, b in zip(idx, idx[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


y2 = spread([RD["d2"][p] for p in pol]); y1 = spread([RD["d1"][p] for p in pol], .016)
ax[2].plot([0, 1], [RD["u1"], RD["u2"]], "--", color="#555555", marker="o", ms=4.2, lw=1.4, mfc="white")
ax[2].annotate("uniform grid", xy=(1.07, RD["u2"]), fontsize=6.2, color="#555555", va="center")
for i, p in enumerate(pol):
    k = LAB[p]; c = STYLE[k][1]
    ax[2].plot([0, 1], [RD["d1"][p], RD["d2"][p]], "-", color=c, marker="o", ms=4.2, lw=1.7, mfc=c, mec="white", mew=.8)
    ax[2].annotate(f"{STYLE[k][0]} ({order2.index(p) + 1})", xy=(1.07, y2[i]), fontsize=6.2, color=c, va="center")
    ax[2].annotate(f"{order1.index(p) + 1}", xy=(-0.11, y1[i]), fontsize=6.0, color=c, va="center", ha="center")
ax[2].set_xlim(-.22, 2.0); ax[2].set_ylim(.38, .80); ax[2].set_xticks([0, 1])
ax[2].set_xticklabels(["draw 1", "draw 2"]); ax[2].set_yticklabels([]); ax[2].grid(alpha=.25, lw=.4, axis="y")
ax[2].set_title("(c) the same protocol, redrawn", fontsize=7.4, pad=3)
ax[2].set_xlabel("held-out half (rank in parentheses)")
fig.tight_layout(pad=0.35, w_pad=0.9)
fig.savefig(f"{OUT}/fig_axes_camera.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
_rgb(f"{OUT}/fig_axes_camera.png")
print("wrote the three camera figures")
