"""GPU-side latency for the end-to-end cost model: VLM forward as a function of
frame budget, and the CLIP front-end as a function of pool size. Pure GPU work on
pre-decoded frames, so it is independent of host decode load (which
scripts/measure_decode.py times separately).

Run: CUDA_VISIBLE_DEVICES=3 python scripts/measure_gpu_latency.py --out results/decode_cost/gpu.json
"""
import os, sys, time, json, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from src.video_io import decode_video
from src.video_vlm import QwenVideoRunner
from src.frontend import FrameEmbedder
from eval.nextqa import load_nextqa_mc

MP = 144 * 28 * 28


def gt(fn, n=7, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t0 = time.time()
        fn(); torch.cuda.synchronize(); ts.append(time.time() - t0)
    return float(np.median(ts)) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/decode_cost/gpu.json")
    ap.add_argument("--budgets", default="1,2,4,8,16,32")
    a = ap.parse_args()
    budgets = [int(x) for x in a.budgets.split(",")]

    runner = QwenVideoRunner(device="cuda", dtype=torch.float16, attn_implementation="sdpa")
    emb = FrameEmbedder(device="cuda")
    items = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet", "data/nextqa", n=6, seed=1)
    pools = []
    for it in items:
        fr, _ = decode_video(it["video_path"], target_fps=2.0, max_frames=128, long_side=320)
        if len(fr) >= 32:
            pools.append((it, fr))
    print(f"benchmarking on {len(pools)} questions", flush=True)

    vlm = {}
    for K in budgets:
        ts = []
        for it, fr in pools:
            sel = [fr[i] for i in np.linspace(0, len(fr) - 1, min(K, len(fr))).round().astype(int)]
            ts.append(gt(lambda: runner.answer_mc(sel, it["question"], it["options"],
                                                  max_pixels=MP), n=5))
        vlm[K] = float(np.mean(ts))
        print(f"  VLM K={K:<3} {vlm[K]:7.1f} ms", flush=True)

    clip = {}
    it, fr = pools[0]
    for T in (16, 27, 32, 54, 64, 108, 128, 180, 216):
        pool = (fr * ((T // len(fr)) + 1))[:T]
        clip[T] = gt(lambda: emb.embed(pool), n=5)
        print(f"  CLIP pool T={T:<4} {clip[T]:7.1f} ms", flush=True)
    txt = gt(lambda: emb.embed_text("what are the birds doing"), n=9)
    print(f"  CLIP text {txt:.1f} ms")

    res = {"vlm_ms": vlm, "clip_pool_ms": clip, "clip_text_ms": txt,
           "note": "A100, fp16+sdpa, 144 vision tokens/frame, CLIP-ViT-L @112px"}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
