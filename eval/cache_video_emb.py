"""Mean CLIP embedding per video, for building HARD distractor sets.

The needle protocol drew distractors uniformly at random from other videos, which
a CLIP-based selector may find easy to reject. To test that, we need distractors
that are semantically close to the needle (nearest neighbours in CLIP space) or
close to the question itself (adversarial for a relevance-scored selector). Both
need a per-video embedding, cached once here.

Run: CUDA_VISIBLE_DEVICES=0 python eval/cache_video_emb.py --shard 0/4
"""
import os, sys, argparse, json
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.nextqa import load_nextqa_mc
from eval.run_needle import sample_clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", default="temporal,descriptive")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", default="results/video_emb")
    a = ap.parse_args()
    i, N = (int(x) for x in a.shard.split("/"))
    os.makedirs(a.out, exist_ok=True)

    items = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet", "data/nextqa",
                           n=None, seed=0, types=a.types.split(","))
    paths = sorted({it["video_path"] for it in items})[i::N]
    from src.frontend import FrameEmbedder
    emb = FrameEmbedder(device="cuda")
    out = {}
    for k, p in enumerate(paths):
        try:
            fr = sample_clip(p, 2.0, a.frames)
            if len(fr) < 2: continue
            e = emb.embed(fr)
            e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
            v = e.mean(0); out[p] = (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)
        except Exception as ex:
            print("skip", p, ex, flush=True)
        if k % 50 == 0: print(f"  [{k+1}/{len(paths)}]", flush=True)
    np.savez_compressed(os.path.join(a.out, f"shard{i}.npz"),
                        paths=np.array(list(out)), emb=np.stack(list(out.values())))
    print(f"cached {len(out)} videos -> shard{i}")


if __name__ == "__main__":
    main()
