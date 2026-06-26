"""End-to-end smoke test on a few NExT-QA questions: decode -> cheap signals ->
CLIP embed -> policy select -> Qwen2-VL MC answer. Validates wiring + that
content-aware selection at least *runs* and reports cost. Not a real eval.

Run: CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       python scripts/smoke_test.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import decode_video, motion_energy
from src.frontend import FrameEmbedder
from src.video_vlm import QwenVideoRunner
from src import policies as P
from eval.nextqa import load_nextqa_mc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARQUET = os.path.join(ROOT, "data/nextqa/MC/test-00000-of-00001.parquet")
VIDEO_DIR = os.path.join(ROOT, "data/nextqa")


def main():
    items = load_nextqa_mc(PARQUET, VIDEO_DIR, n=4, seed=1)
    print(f"loaded {len(items)} questions")
    t = time.time()
    runner = QwenVideoRunner(device="cuda")
    embedder = FrameEmbedder(device="cuda")
    print(f"models loaded in {time.time()-t:.1f}s")

    for it in items:
        frames, ts = decode_video(it["video_path"], target_fps=2.0,
                                  max_frames=128, long_side=320)
        T = len(frames)
        motion = motion_energy(frames)
        emb = embedder.embed(frames)
        drift = embedder.drift(emb)
        ctx = {"T": T, "motion": motion, "drift": drift, "emb": emb}
        print(f"\nvideo {it['video_id']} pool_T={T} | {it['qtype']}: {it['question']}")
        print(f"  options: {it['options']}  gold={it['gold']}({chr(65+it['gold'])})")
        for K in (4, 8):
            for pol in ("uniform", "motion", "diversity", "hybrid"):
                idx = P.select(pol, ctx, K)
                sel = [frames[i] for i in idx]
                r = runner.answer_mc(sel, it["question"], it["options"],
                                     gold_idx=it["gold"], max_pixels=144 * 28 * 28)
                mark = "OK " if r.correct else "xx "
                print(f"  K={K:2d} {pol:<10} pred={r.pred} {mark} "
                      f"vtok={r.vision_tokens:4d} idx={list(idx)}")


if __name__ == "__main__":
    main()
