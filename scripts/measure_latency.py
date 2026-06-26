"""Measured wall-clock latency (A100, fp16+sdpa) to back the FLOPs claim with real
speedup. Times the VLM forward as a function of frame budget K, plus the CLIP
front-end overhead, and reports the end-to-end speedup of glance@K_small vs
full@K_big. Proper warmup + cuda.synchronize + repeats.

Run: CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       python scripts/measure_latency.py
"""
import os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from src.video_io import decode_video
from src.video_vlm import QwenVideoRunner
from src.frontend import FrameEmbedder
from src import policies as P
from eval.nextqa import load_nextqa_mc

MP = 144 * 28 * 28


def timed(fn, n=5, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = []
    for _ in range(n):
        torch.cuda.synchronize(); s = time.time()
        fn(); torch.cuda.synchronize(); t.append(time.time() - s)
    return float(np.median(t))


def main():
    runner = QwenVideoRunner(device="cuda", dtype=torch.float16, attn_implementation="sdpa")
    emb = FrameEmbedder(device="cuda")
    items = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet", "data/nextqa", n=8, seed=1)
    pools = []
    for it in items:
        fr, _ = decode_video(it["video_path"], target_fps=2.0, max_frames=128, long_side=320)
        if len(fr) >= 32:
            pools.append((it, fr))
    print(f"benchmarking on {len(pools)} questions\n")

    Ks = [4, 8, 16, 32]
    vlm_ms = {}
    for K in Ks:
        ts = []
        for it, fr in pools:
            sel = fr[:K]
            ts.append(timed(lambda: runner.answer_mc(sel, it["question"], it["options"], max_pixels=MP), n=3))
        vlm_ms[K] = np.mean(ts) * 1000
    # CLIP front-end cost over a 64-frame pool
    fe = np.mean([timed(lambda: (emb.embed(fr[:64]), emb.embed_text(it["question"])), n=3) for it, fr in pools]) * 1000

    print(f"{'K':>4}{'VLM ms':>10}")
    for K in Ks:
        print(f"{K:>4}{vlm_ms[K]:>10.1f}")
    print(f"\nCLIP front-end (64-frame pool + question): {fe:.1f} ms")
    full = vlm_ms[32]
    for K in (4, 8):
        glance = vlm_ms[K] + fe
        print(f"glance@{K} (VLM {vlm_ms[K]:.0f} + front-end {fe:.0f} = {glance:.0f} ms) vs "
              f"full@32 ({full:.0f} ms)  ->  {full/glance:.2f}x faster end-to-end, "
              f"{full/vlm_ms[K]:.2f}x on the VLM alone")


if __name__ == "__main__":
    main()
