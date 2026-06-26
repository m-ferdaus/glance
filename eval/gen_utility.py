"""Generate per-frame utility labels to TRAIN a frame selector (SeViLA-style:
a trained module that scores how useful a frame is for answering the question).

For each (question, frame) on a NExT-QA split disjoint from evaluation, we show the
VLM that single frame and record P(gold option) and single-frame correctness. The
trained selector (eval/train_selector.py) regresses this utility from cheap CLIP
features; at test it selects the top-K frames by predicted utility, and we compare
it to the training-free cosine-relevance policy at equal budget.

Run: CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       python eval/gen_utility.py --n_train 250 --frames 24 --out results/selector
"""
from __future__ import annotations

import os
import sys
import argparse
import random

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import decode_video
from eval.nextqa import load_nextqa_mc


def softmax(x):
    x = np.asarray(x, np.float64) - np.max(x)
    e = np.exp(x)
    return e / e.sum()


def disjoint_train(parquet, video_dir, n_train, eval_n=600, seed=0):
    allit = load_nextqa_mc(parquet, video_dir, n=None)
    rng = random.Random(seed)
    eval_uids = {f"{it['video_id']}:{it['qid']}"
                 for it in rng.sample(allit, min(eval_n, len(allit)))}
    pool = [it for it in allit if f"{it['video_id']}:{it['qid']}" not in eval_uids]
    return random.Random(seed + 123).sample(pool, min(n_train, len(pool)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/nextqa/MC/test-00000-of-00001.parquet")
    ap.add_argument("--video_dir", default="data/nextqa")
    ap.add_argument("--n_train", type=int, default=250)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--max_pixels_tokens", type=int, default=144)
    ap.add_argument("--out", default="results/selector")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    max_pixels = a.max_pixels_tokens * 28 * 28

    items = disjoint_train(a.parquet, a.video_dir, a.n_train)
    print(f"[gen] {len(items)} disjoint train questions, {a.frames} frames each", flush=True)

    from src.video_vlm import QwenVideoRunner
    from src.frontend import FrameEmbedder
    runner = QwenVideoRunner(device="cuda")
    embedder = FrameEmbedder(device="cuda")

    FE, QE, UTIL, CORR = [], [], [], []
    import time
    t0 = time.time()
    for qi, it in enumerate(items):
        frames, _ = decode_video(it["video_path"], target_fps=2.0,
                                 max_frames=128, long_side=320)
        if len(frames) > a.frames:
            idx = np.linspace(0, len(frames) - 1, a.frames).round().astype(int)
            frames = [frames[i] for i in idx]
        if len(frames) < 2:
            continue
        emb = embedder.embed(frames)
        qe = embedder.embed_text(it["question"] + " " + " ".join(it["options"]))[0]
        gl = it["gold"]
        for j, f in enumerate(frames):
            r = runner.answer_mc([f], it["question"], it["options"],
                                 gold_idx=gl, max_pixels=max_pixels)
            letters = list(r.logits.keys())
            p = softmax([r.logits[L] for L in letters])
            util = float(p[gl]) if gl < len(p) else 0.0
            FE.append(emb[j]); QE.append(qe); UTIL.append(util); CORR.append(int(r.correct))
        if qi % 20 == 0:
            print(f"[gen {qi}/{len(items)}] pairs={len(UTIL)} "
                  f"t={time.time()-t0:.0f}s", flush=True)
    np.savez(os.path.join(a.out, "utility.npz"),
             frame_emb=np.array(FE, np.float32), q_emb=np.array(QE, np.float32),
             utility=np.array(UTIL, np.float32), correct=np.array(CORR, np.int32))
    print(f"[done] {len(UTIL)} (frame,q) pairs -> {a.out}/utility.npz "
          f"| mean util={np.mean(UTIL):.3f} mean corr={np.mean(CORR):.3f}", flush=True)


if __name__ == "__main__":
    main()
