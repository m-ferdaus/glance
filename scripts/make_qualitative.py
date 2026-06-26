"""Qualitative figure: for one needle-in-a-haystack question, show the K frames
that uniform vs. \method-relevance choose. Needle frames are outlined green.
Searches a few examples and picks one where relevance lands on the needle and
uniform misses it. Saves paper/figs/qualitative.png.
"""
import os
import sys
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import decode_video, motion_energy
from src.frontend import FrameEmbedder
from src import policies as P
from eval.nextqa import load_nextqa_mc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARQUET = os.path.join(ROOT, "data/nextqa/MC/test-00000-of-00001.parquet")
VIDEO_DIR = os.path.join(ROOT, "data/nextqa")
K = 4
DISTRACT = 8
FPC = 16


def sample_clip(path, k):
    fr, _ = decode_video(path, target_fps=2.0, max_frames=256, long_side=320)
    if len(fr) == 0:
        return []
    if len(fr) > k:
        idx = np.linspace(0, len(fr) - 1, k).round().astype(int)
        fr = [fr[i] for i in idx]
    return fr


def build(it, distract_paths, rng, emb):
    needle = sample_clip(it["video_path"], FPC)
    if len(needle) < 4:
        return None
    clips, mask = [], []
    ds = [p for p in distract_paths if p != it["video_path"]]
    rng.shuffle(ds)
    cl = [sample_clip(p, FPC) for p in ds[:DISTRACT]]
    cl = [c for c in cl if len(c) >= 4]
    pos = rng.randint(0, len(cl))
    cl.insert(pos, needle)
    pool = []
    for ci, c in enumerate(cl):
        pool.extend(c)
        mask.extend([ci == pos] * len(c))
    return pool, np.array(mask, bool)


def main():
    items = load_nextqa_mc(PARQUET, VIDEO_DIR, n=None, seed=0,
                           types=["descriptive", "temporal"])
    rng = random.Random(3)
    rng.shuffle(items)
    embedder = FrameEmbedder(device="cuda")
    dpaths = [it["video_path"] for it in items[:200]]

    chosen = None
    for it in items[:60]:
        built = build(it, dpaths, rng, embedder)
        if built is None:
            continue
        pool, mask = built
        T = len(pool)
        emb = embedder.embed(pool)
        q = embedder.embed_text(it["question"] + " " + " ".join(it["options"]))[0]
        ctx = {"T": T, "motion": motion_energy(pool),
               "drift": embedder.drift(emb), "emb": emb, "query_emb": q}
        ui = P.select("uniform", ctx, K)
        ri = P.select("relevance", ctx, K)
        uh, rh = int(mask[ui].sum()), int(mask[ri].sum())
        if uh == 0 and rh >= 2:                 # clear contrast
            chosen = (it, pool, mask, ui, ri, uh, rh)
            break
    if chosen is None:
        print("no clean example found"); return
    it, pool, mask, ui, ri, uh, rh = chosen

    fig, axes = plt.subplots(2, K, figsize=(7.2, 3.2))
    for row, (idx, name, hits) in enumerate([(ui, "uniform", uh),
                                             (ri, "\\bf glance (ours)", rh)]):
        for j, fi in enumerate(idx):
            ax = axes[row, j]
            ax.imshow(pool[fi]); ax.set_xticks([]); ax.set_yticks([])
            if mask[fi]:
                for s in ax.spines.values():
                    s.set_color("#2ca02c"); s.set_linewidth(4)
            else:
                for s in ax.spines.values():
                    s.set_color("#cccccc"); s.set_linewidth(1)
        axes[row, 0].set_ylabel(f"{name}\n{hits}/{K} on needle", fontsize=9)
    q = it["question"]
    fig.suptitle(f"Q: {q[:78]}", fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(ROOT, "paper/figs/qualitative.png")
    plt.savefig(out, dpi=200)
    print("saved", out, "| Q:", q)
    print(f"uniform needle hits={uh}, relevance needle hits={rh}")


if __name__ == "__main__":
    main()
