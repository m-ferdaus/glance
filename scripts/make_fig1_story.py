"""Figure 1 teaser: the v1 schematic's message, rebuilt entirely on measured data.

The submitted version made this point with 24 rounded rectangles standing in for
frames and a synthetic Gaussian for "question relevance" (scripts/make_fig1.py).
The message was right; the rendering was a drawing of the idea. This version keeps
the message and replaces every element with the real thing:

  row 1  the actual decoded candidate pool, answer segment outlined
  row 2  the actual CLIP relevance the selectors consume, not a Gaussian
  row 3  the frames a uniform grid and a question-conditioned selector really
         encode at the same budget, with their real needle-hit counts

Nothing here is a claim about WHICH selector is best: row 3's lower strip is one
question-conditioned policy, and the aggregate over all four is Fig. 2(b).

Writes figs/fig1_story.png (NOT fig1_teaser.png, which the appendix still uses).

Run: CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       python scripts/make_fig1_story.py
"""
import os, sys, random
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from src.video_io import decode_video
from src import policies as P
from eval.nextqa import load_nextqa_mc

FPC, NDIST, K = 24, 8, 4
COL = 6.95                                  # true printed width, inches
GREEN, RED, BLUE, GREY = "#2ecc71", "#d62728", "#3b6fb0", "#6e6e6e"


def build(seed=0):
    """Rebuild a needle stream exactly as the protocol does. Keep one where the
    contrast is visible, and say so in the caption rather than implying it is
    typical -- the aggregate is Fig. 2(b)."""
    items = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet", "data/nextqa",
                           n=None, seed=seed, types=["temporal", "descriptive"])
    rng = random.Random(seed); rng.shuffle(items)
    from src.frontend import FrameEmbedder
    emb = FrameEmbedder(device="cuda")

    def clip(path):
        fr, _ = decode_video(path, target_fps=2.0, max_frames=256, long_side=320)
        if len(fr) > FPC:
            fr = [fr[i] for i in np.linspace(0, len(fr) - 1, FPC).round().astype(int)]
        return fr

    for it in items[:60]:
        needle = clip(it["video_path"])
        if len(needle) < FPC:
            continue
        others = [p for p in (x["video_path"] for x in items) if p != it["video_path"]]
        rng.shuffle(others)
        clips = [c for c in (clip(p) for p in others[:NDIST]) if len(c) >= FPC]
        if len(clips) < NDIST:
            continue
        pos = rng.randint(0, len(clips))
        clips.insert(pos, needle)
        pool, mask = [], []
        for i, c in enumerate(clips):
            pool += c; mask += [i == pos] * len(c)
        mask = np.array(mask, bool)
        e = emb.embed(pool)
        q = emb.embed_text(it["question"] + " " + " ".join(it["options"]))[0]
        ctx = {"T": len(pool), "emb": e, "query_emb": q}
        sel = P.select("relevance", ctx, K)
        uni = P.select("uniform", {"T": len(pool)}, K)
        # the contrast v1's schematic asserted: the grid misses, the selector lands
        if mask[sel].sum() >= 2 and mask[uni].sum() == 0:
            en = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
            return pool, mask, en @ (q / (np.linalg.norm(q) + 1e-8)), sel, uni, it
    raise SystemExit("no suitable stream found")


CACHE = "results/fig1_story_cache.npz"
TH, TW = 46, 62
if os.path.exists(CACHE) and "--rebuild" not in sys.argv:
    z = np.load(CACHE)
    tiles_all, mask, rel, sel, uni = (z["tiles"], z["mask"], z["rel"], z["sel"], z["uni"])
    print("loaded cached stream")
else:
    pool, mask, rel, sel, uni, it = build()
    tiles_all = np.stack([np.asarray(Image.fromarray(np.asarray(f).astype(np.uint8))
                                     .resize((TW, TH))) for f in pool])
    np.savez_compressed(CACHE, tiles=tiles_all, mask=mask, rel=rel, sel=sel, uni=uni)
T = len(tiles_all)
seg = np.flatnonzero(mask)
print(f"T={T}, answer segment {seg[0]}-{seg[-1]} ({mask.sum()} frames), "
      f"uniform hits {mask[uni].sum()}/{K}, selector hits {mask[sel].sum()}/{K}")

plt.rcParams.update({"font.size": 7.0, "font.family": "DejaVu Sans",
                     "axes.linewidth": .7, "xtick.labelsize": 6.6,
                     "ytick.labelsize": 6.6})
fig = plt.figure(figsize=(COL, 2.62))
gs = fig.add_gridspec(3, 2, height_ratios=[.62, 1.0, .78], hspace=.62, wspace=.05,
                      left=.085, right=.995, top=.86, bottom=.06)

def tile(i):
    return tiles_all[i]


# --- row 1: the candidate pool ---------------------------------------------
NTH = 36
idx = np.linspace(0, T - 1, NTH).round().astype(int)
ax0 = fig.add_subplot(gs[0, :])
strip = np.concatenate([tile(i) for i in idx], axis=1)
ax0.imshow(strip, aspect="auto"); ax0.set_xticks([]); ax0.set_yticks([])
w = strip.shape[1] / NTH
for k, i in enumerate(idx):
    if mask[i]:
        ax0.add_patch(Rectangle((k * w, 0), w, strip.shape[0], fill=False,
                                ec=GREEN, lw=2.2, zorder=3))
for s in ax0.spines.values():
    s.set_visible(False)
ax0.set_ylabel("candidate\npool $f_{1:T}$", fontsize=6.6, rotation=0,
               ha="right", va="center", labelpad=6)
ax0.set_title(f"a long, redundant stream: $T{{=}}{T}$ frames, the answer in "
              f"{int(mask.sum())} of them", fontsize=7.4, pad=4)

# --- row 2: the relevance signal the selectors actually consume -------------
ax1 = fig.add_subplot(gs[1, :])
ax1.plot(np.arange(T), rel, color="#4a7ebb", lw=.85, zorder=2)
ax1.axvspan(seg[0], seg[-1], color=GREEN, alpha=.28, lw=0, zorder=1)
for j, s in enumerate(uni):
    ax1.axvline(s, color=BLUE, lw=1.15, ls="--", zorder=3,
                label="uniform grid encodes" if j == 0 else None)
for j, s in enumerate(sel):
    ax1.axvline(s, color=RED, lw=1.15, zorder=4,
                label="selector encodes" if j == 0 else None)
ax1.set_xlim(0, T - 1)
ax1.set_ylabel("CLIP\nrelevance $r_t$", fontsize=6.6, rotation=0,
               ha="right", va="center", labelpad=6)
ax1.tick_params(axis="y", labelleft=False, left=False)
from matplotlib.patches import Patch
h, l = ax1.get_legend_handles_labels()
h.append(Patch(facecolor=GREEN, alpha=.28)); l.append("answer segment")
ax1.legend(h, l, frameon=False, fontsize=6.3, ncol=3, loc="lower center",
           bbox_to_anchor=(.5, 1.02), handlelength=1.6, borderpad=.1,
           columnspacing=1.4)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)

# --- row 3: what each policy actually encodes ------------------------------
for col, (picks, name, colr) in enumerate(
        [(uni, "uniform grid", BLUE), (sel, "question-conditioned selector", RED)]):
    ax = fig.add_subplot(gs[2, col])
    st = np.concatenate([tile(i) for i in picks], axis=1)
    ax.imshow(st, aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
    ww = st.shape[1] / len(picks)
    for k, i in enumerate(picks):
        if mask[i]:
            ax.add_patch(Rectangle((k * ww, 0), ww, st.shape[0], fill=False,
                                   ec=GREEN, lw=2.4, zorder=3))
    for s in ax.spines.values():
        s.set_edgecolor(colr); s.set_linewidth(1.3)
    hits = int(mask[picks].sum())
    ax.set_title(f"{name}: {hits} of {K} on the answer",
                 fontsize=7.0, color=colr, pad=3)

_out = os.path.join(os.environ.get("GLANCE_OUT", "outputs"), "figs"); os.makedirs(_out, exist_ok=True)
fig.savefig(os.path.join(_out, "fig1_story.png"),
            dpi=400, bbox_inches="tight", pad_inches=0.02)
print("wrote figs/fig1_story.png")
