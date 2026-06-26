"""Closed-loop ACTIVE glancing trace runner.

The VLM glances at the most question-relevant frames, answers, and reads its own
answer-margin (top-1 minus top-2 option probability) as a confidence signal; if it
is not confident it requests more glances and re-answers. Easy questions stop
early, hard ones get more frames, so the budget is spent adaptively.

For efficiency we record ONE increasing-budget rollout per question in relevance
order, logging (size, vision_tokens, correct, margin) at each step. Any confidence
threshold tau is then simulated post-hoc (stop at the first size whose margin>=tau)
by eval/active_analysis.py, so the whole tau-sweep Pareto comes from a single
rollout. We also log uniform-order correctness at the same sizes as the baseline.

Run: CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       python eval/run_active.py --dataset nextqa --n 300 --out results/active_nextqa
"""
from __future__ import annotations

import os
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import decode_video, motion_energy
from src import policies as P
from eval.nextqa import load_nextqa_mc
from eval.egoschema import load_egoschema_mc


def margin_of(logits):
    """top-1 minus top-2 option probability from the per-letter logits."""
    vals = np.array(list(logits.values()), np.float64)
    vals = vals - vals.max()
    p = np.exp(vals); p = p / p.sum()
    p = np.sort(p)[::-1]
    return float(p[0] - (p[1] if len(p) > 1 else 0.0))


def relevance_order(ctx):
    q, emb = ctx["query_emb"], ctx["emb"]
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    r = e @ (q / (np.linalg.norm(q) + 1e-8))
    return list(np.argsort(-r))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nextqa", choices=["nextqa", "egoschema"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizes", default="1,2,3,4,6,8,12,16")
    ap.add_argument("--pool_fps", type=float, default=2.0)
    ap.add_argument("--max_pool", type=int, default=128)
    ap.add_argument("--seek", action="store_true")
    ap.add_argument("--max_pixels_tokens", type=int, default=144)
    ap.add_argument("--out", default="results/active_nextqa")
    return ap.parse_args()


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    sizes = [int(s) for s in a.sizes.split(",")]
    max_pixels = a.max_pixels_tokens * 28 * 28
    if a.dataset == "nextqa":
        items = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet",
                               "data/nextqa", n=a.n, seed=a.seed)
        fps, mp, seek = a.pool_fps, a.max_pool, a.seek
    else:
        items = load_egoschema_mc("data/egoschema/Subset/test-00000-of-00001.parquet",
                                  "data/egoschema", n=a.n, seed=a.seed)
        fps, mp, seek = 1.0, 180, a.seek
    print(f"[active] {len(items)} questions, sizes={sizes}", flush=True)

    from src.video_vlm import QwenVideoRunner
    from src.frontend import FrameEmbedder
    runner = QwenVideoRunner(device="cuda")
    embedder = FrameEmbedder(device="cuda")

    fout = open(os.path.join(a.out, "traces.jsonl"), "w")
    t0 = time.time(); n_done = 0
    for qi, it in enumerate(items):
        try:
            frames, _ = decode_video(it["video_path"], target_fps=fps,
                                     max_frames=mp, long_side=320, seek=seek)
        except Exception:
            continue
        T = len(frames)
        if T < 2:
            continue
        emb = embedder.embed(frames)
        ctx = {"T": T, "emb": emb,
               "query_emb": embedder.embed_text(it["question"] + " " + " ".join(it["options"]))[0]}
        order = relevance_order(ctx)

        trace = []                                   # relevance-order active rollout
        for K in sizes:
            if K > T:
                break
            sel = [frames[i] for i in order[:K]]
            r = runner.answer_mc(sel, it["question"], it["options"],
                                 gold_idx=it["gold"], max_pixels=max_pixels)
            trace.append(dict(size=K, vtok=r.vision_tokens, correct=int(r.correct),
                              margin=margin_of(r.logits)))
        # uniform-order baseline at the same sizes
        ubase = []
        for K in sizes:
            if K > T:
                break
            sel = [frames[i] for i in P.select_uniform(ctx, K)]
            r = runner.answer_mc(sel, it["question"], it["options"],
                                 gold_idx=it["gold"], max_pixels=max_pixels)
            ubase.append(dict(size=K, vtok=r.vision_tokens, correct=int(r.correct)))
        fout.write(json.dumps(dict(qid=it["qid"], video_id=it["video_id"],
                   group=it.get("group", "?"), pool_T=T,
                   active=trace, uniform=ubase)) + "\n")
        fout.flush(); n_done += 1
        if qi % 10 == 0:
            print(f"[{qi+1}/{len(items)}] done={n_done} t={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"[done] {n_done} traces -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
