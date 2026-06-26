"""Closed-loop ACTIVE glancing on the needle-in-a-haystack protocol. Same active
rollout as eval/run_active.py (glance most-relevant frames, read the answer-margin,
keep glancing until confident) but on the streaming needle stream, where question
difficulty varies enormously (some needles are found in one glance, others need
many), so the adaptive budget should help most. Records the relevance-order active
trace + uniform baseline at matched sizes; tau swept post-hoc by active_analysis.py.

Run: CUDA_VISIBLE_DEVICES=3 ... python eval/run_active_needle.py --n 150 --distractors 8
"""
from __future__ import annotations

import os
import sys
import json
import time
import random
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import decode_video
from src import policies as P
from eval.nextqa import load_nextqa_mc
from eval.run_active import margin_of, relevance_order


def sample_clip(path, fps, k, long_side=320):
    fr, _ = decode_video(path, target_fps=fps, max_frames=256, long_side=long_side)
    if len(fr) == 0:
        return []
    if len(fr) > k:
        idx = np.linspace(0, len(fr) - 1, k).round().astype(int)
        fr = [fr[i] for i in idx]
    return fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--distractors", type=int, default=8)
    ap.add_argument("--frames_per_clip", type=int, default=24)
    ap.add_argument("--sizes", default="1,2,3,4,6,8,12,16,24,32")
    ap.add_argument("--pool_fps", type=float, default=2.0)
    ap.add_argument("--max_pixels_tokens", type=int, default=144)
    ap.add_argument("--out", default="results/active_needle")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sizes = [int(s) for s in a.sizes.split(",")]
    max_pixels = a.max_pixels_tokens * 28 * 28

    items = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet", "data/nextqa",
                           n=None, seed=a.seed, types=["temporal", "descriptive"])
    rng = random.Random(a.seed); rng.shuffle(items)
    needles = items[: a.n]
    dpaths = [it["video_path"] for it in items]
    print(f"[active-needle] {len(needles)} needles, {a.distractors} distractors", flush=True)

    from src.video_vlm import QwenVideoRunner
    from src.frontend import FrameEmbedder
    runner = QwenVideoRunner(device="cuda")
    embedder = FrameEmbedder(device="cuda")

    fout = open(os.path.join(a.out, "traces.jsonl"), "w")
    t0 = time.time(); n_done = 0
    for qi, it in enumerate(needles):
        needle = sample_clip(it["video_path"], a.pool_fps, a.frames_per_clip)
        if len(needle) < 4:
            continue
        ds = [p for p in dpaths if p != it["video_path"]]; rng.shuffle(ds)
        clips = [sample_clip(p, a.pool_fps, a.frames_per_clip) for p in ds[:a.distractors]]
        clips = [c for c in clips if len(c) >= 4]
        pos = rng.randint(0, len(clips)); clips.insert(pos, needle)
        pool, mask = [], []
        for ci, c in enumerate(clips):
            pool.extend(c); mask.extend([ci == pos] * len(c))
        mask = np.array(mask, bool); T = len(pool)
        emb = embedder.embed(pool)
        ctx = {"T": T, "emb": emb,
               "query_emb": embedder.embed_text(it["question"] + " " + " ".join(it["options"]))[0]}
        order = relevance_order(ctx)

        trace, ubase = [], []
        for K in sizes:
            if K > T:
                break
            r = runner.answer_mc([pool[i] for i in order[:K]], it["question"],
                                 it["options"], gold_idx=it["gold"], max_pixels=max_pixels)
            trace.append(dict(size=K, vtok=r.vision_tokens, correct=int(r.correct),
                              margin=margin_of(r.logits)))
        for K in sizes:
            if K > T:
                break
            r = runner.answer_mc([pool[i] for i in P.select_uniform(ctx, K)], it["question"],
                                 it["options"], gold_idx=it["gold"], max_pixels=max_pixels)
            ubase.append(dict(size=K, vtok=r.vision_tokens, correct=int(r.correct)))
        fout.write(json.dumps(dict(qid=it["qid"], video_id=it["video_id"], group="needle",
                   pool_T=T, active=trace, uniform=ubase)) + "\n")
        fout.flush(); n_done += 1
        if qi % 10 == 0:
            print(f"[{qi+1}/{len(needles)}] done={n_done} t={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"[done] {n_done} traces -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
