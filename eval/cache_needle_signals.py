"""Cache per-question CLIP relevance + needle mask for the needle protocol.

Selection policies are pure functions of these signals, so caching them lets us
sweep policy designs offline (seconds) and spend GPU time only on the shortlist.
Reproduces run_needle.py's stream construction exactly (same seed, same rng draw
order), so the cached pools are the ones the VLM runs used.

Run: CUDA_VISIBLE_DEVICES=0 python eval/cache_needle_signals.py --n 150
"""
import os, sys, json, zlib, random, argparse
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.video_io import decode_video, motion_energy
from eval.nextqa import load_nextqa_mc
from eval.run_needle import sample_clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--distractors", type=int, default=8)
    ap.add_argument("--frames_per_clip", type=int, default=24)
    ap.add_argument("--types", default="temporal,descriptive")
    ap.add_argument("--out", default="results/needle_signals.npz")
    a = ap.parse_args()

    items = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet", "data/nextqa",
                           n=None, seed=a.seed, types=a.types.split(","))
    rng = random.Random(a.seed); rng.shuffle(items)
    needles = items[: a.n]
    pool_paths = [it["video_path"] for it in items]

    from src.frontend import FrameEmbedder
    emb = FrameEmbedder(device="cuda")

    R, M, Q = [], [], []
    for qi, it in enumerate(needles):
        nf = sample_clip(it["video_path"], 2.0, a.frames_per_clip)
        min_ok = min(4, a.frames_per_clip)
        if len(nf) < min_ok:
            continue
        ds = [p for p in pool_paths if p != it["video_path"]]
        rng.shuffle(ds)
        clips = [sample_clip(p, 2.0, a.frames_per_clip) for p in ds[: a.distractors]]
        clips = [c for c in clips if len(c) >= min_ok]
        pos = rng.randint(0, len(clips))
        clips.insert(pos, nf)
        pool, mask = [], []
        for ci, c in enumerate(clips):
            pool.extend(c); mask.extend([ci == pos] * len(c))
        e = emb.embed(pool)
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
        qe = emb.embed_text(it["question"] + " " + " ".join(it["options"]))[0]
        qe = qe / (np.linalg.norm(qe) + 1e-8)
        R.append((e @ qe).astype(np.float32)); M.append(np.array(mask, bool))
        Q.append(zlib.crc32(f"{it['video_id']}:{it['qid']}".encode()))
        if qi % 25 == 0:
            print(f"  [{qi+1}/{len(needles)}] T={len(pool)}", flush=True)
    L = min(len(x) for x in R)
    np.savez_compressed(a.out,
                        rel=np.stack([r[:L] for r in R]),
                        mask=np.stack([m[:L] for m in M]),
                        seed=np.array(Q))
    print(f"cached {len(R)} questions, T={L} -> {a.out}")


if __name__ == "__main__":
    main()
