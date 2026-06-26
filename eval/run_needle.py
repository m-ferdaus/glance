"""Needle-in-a-haystack STREAMING protocol — the decisive test of the thesis.

We embed a NExT-QA clip (the "needle", whose localizable question we ask) inside
a long stream of DISTRACTOR clips (the "haystack"). The answer lives in a small
fraction (~1/(D+1)) of the stream. Uniform sampling must spend most of its budget
on irrelevant distractor frames; a question-conditioned glance policy should home
in on the needle and answer correctly at far lower budget.

This is exactly the budgeted-streaming regime the paper motivates (surveillance /
dashcam / wearable QA: "did event X happen?", "when did the car run the light?")
— localizable queries over long redundant streams. We report accuracy-vs-budget
AND needle-recall (fraction of glanced frames that landed on the needle).

Run: CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       python eval/run_needle.py --n 200 --distractors 5 --budgets 1,2,4,8,16,32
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
from src.video_io import decode_video, motion_energy
from src import policies as P
from eval.nextqa import load_nextqa_mc


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/nextqa/MC/test-00000-of-00001.parquet")
    ap.add_argument("--video_dir", default="data/nextqa")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--types", default="temporal,descriptive",
                    help="needle question groups (localizable ones)")
    ap.add_argument("--distractors", type=int, default=5, help="haystack clips per needle")
    ap.add_argument("--frames_per_clip", type=int, default=24)
    ap.add_argument("--budgets", default="1,2,4,8,16,32")
    ap.add_argument("--policies", default="uniform,motion,diversity,relevance,relevance_div")
    ap.add_argument("--pool_fps", type=float, default=2.0)
    ap.add_argument("--max_pixels_tokens", type=int, default=144)
    ap.add_argument("--model_id", default="Qwen/Qwen2-VL-7B-Instruct")
    ap.add_argument("--out", default="results/needle")
    return ap.parse_args()


def sample_clip(path, fps, k, long_side=320):
    frames, _ = decode_video(path, target_fps=fps, max_frames=256, long_side=long_side)
    if len(frames) == 0:
        return []
    if len(frames) > k:
        idx = np.linspace(0, len(frames) - 1, k).round().astype(int)
        frames = [frames[i] for i in idx]
    return frames


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    budgets = [int(x) for x in a.budgets.split(",")]
    pols = a.policies.split(",")
    types = a.types.split(",")
    max_pixels = a.max_pixels_tokens * 28 * 28

    items = load_nextqa_mc(a.parquet, a.video_dir, n=None, seed=a.seed, types=types)
    rng = random.Random(a.seed)
    rng.shuffle(items)
    needles = items[: a.n]
    distractor_pool = [it["video_path"] for it in items]  # reuse videos as distractors
    print(f"[needle] {len(needles)} needles | {a.distractors} distractors each "
          f"| frames/clip={a.frames_per_clip} | needle fraction≈1/{a.distractors+1}",
          flush=True)

    from src.frontend import FrameEmbedder
    if "onevision" in a.model_id.lower():
        from src.llava_ov_runner import LlavaOVRunner
        runner = LlavaOVRunner(model_id=a.model_id, device="cuda")
    else:
        from src.video_vlm import QwenVideoRunner
        runner = QwenVideoRunner(model_id=a.model_id, device="cuda")
    embedder = FrameEmbedder(device="cuda")
    print(f"[model] {a.model_id}", flush=True)

    fout = open(os.path.join(a.out, "records.jsonl"), "w")
    t0 = time.time()
    n_done = 0
    for qi, it in enumerate(needles):
        needle_frames = sample_clip(it["video_path"], a.pool_fps, a.frames_per_clip)
        if len(needle_frames) < 4:
            continue
        # pick distractor videos != needle
        ds = [p for p in distractor_pool if p != it["video_path"]]
        rng.shuffle(ds)
        chosen_d = ds[: a.distractors]
        clips = [sample_clip(p, a.pool_fps, a.frames_per_clip) for p in chosen_d]
        clips = [c for c in clips if len(c) >= 4]
        # insert needle at a random clip position in the stream
        pos = rng.randint(0, len(clips))
        clips.insert(pos, needle_frames)
        # build pool + needle mask
        pool, mask = [], []
        for ci, c in enumerate(clips):
            pool.extend(c)
            mask.extend([ci == pos] * len(c))
        mask = np.array(mask, bool)
        T = len(pool)

        emb = embedder.embed(pool)
        drift = embedder.drift(emb)
        qtext = it["question"] + " " + " ".join(it["options"])
        query_emb = embedder.embed_text(qtext)[0]
        ctx = {"T": T, "motion": motion_energy(pool), "drift": drift,
               "emb": emb, "query_emb": query_emb}

        for K in budgets:
            for pol in pols:
                idx = P.select(pol, ctx, K)
                sel = [pool[i] for i in idx]
                r = runner.answer_mc(sel, it["question"], it["options"],
                                     gold_idx=it["gold"], max_pixels=max_pixels)
                needle_hits = int(mask[idx].sum())
                fout.write(json.dumps(dict(
                    qid=it["qid"], video_id=it["video_id"], qtype=it["qtype"],
                    group=it["group"], policy=pol, budget=K, pred=r.pred,
                    correct=r.correct, n_frames=r.n_frames,
                    vision_tokens=r.vision_tokens, pool_T=T,
                    needle_frac=float(mask.mean()),
                    needle_hits=needle_hits,
                    needle_recall=needle_hits / max(1, int(mask.sum())),
                    needle_precision=needle_hits / max(1, len(idx)))) + "\n")
        fout.flush()
        n_done += 1
        if qi % 10 == 0:
            print(f"[{qi+1}/{len(needles)}] done={n_done} T={T} "
                  f"needle_frac={mask.mean():.2f} t={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"[done] {n_done} needles in {time.time()-t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
