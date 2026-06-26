"""Matched-FLOPs efficiency bake-off: frame selection (ours) vs FastV token
pruning vs uniform, plus the selection-pruning composition, on one FLOPs axis
(src/flops.py). All methods run in the SAME bf16 + eager config so FastV (which
needs attention weights) and the selection methods are directly comparable.

Methods:
  uniform@K, relevance@K           : frame selection (fewer frames)
  fastv (uniform@32 + keep r)      : token pruning (same frames, fewer LLM tokens)
  compose (relevance@K + keep r)   : selection + pruning (the headline)

Run: CUDA_VISIBLE_DEVICES=3 ... python eval/run_efficiency.py --n 200 --out results/eff_vmme
"""
from __future__ import annotations

import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import decode_video, motion_energy
from src import policies as P
from eval.videomme import load_videomme_mc
from eval.nextqa import load_nextqa_mc


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="videomme", choices=["videomme", "nextqa"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budgets", default="4,8,16,32")
    ap.add_argument("--keep_ratios", default="0.1,0.25,0.5,0.75")
    ap.add_argument("--prune_layer", type=int, default=3)
    ap.add_argument("--max_pixels_tokens", type=int, default=144)
    ap.add_argument("--pool_fps", type=float, default=0.5)
    ap.add_argument("--max_pool", type=int, default=180)
    ap.add_argument("--runner", default="qwen", choices=["qwen", "llavaov"])
    ap.add_argument("--out", default="results/eff_vmme")
    return ap.parse_args()


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    budgets = [int(x) for x in a.budgets.split(",")]
    keeps = [float(x) for x in a.keep_ratios.split(",")]
    max_pixels = a.max_pixels_tokens * 28 * 28
    Kbig = max(budgets)

    if a.dataset == "videomme":
        items = load_videomme_mc("data/videomme/videomme/test-00000-of-00001.parquet",
                                 "data/videomme", n=a.n, seed=a.seed,
                                 durations=["medium", "long"], groups=["localizable"])
        fps, mp, seek = a.pool_fps, a.max_pool, True
    else:
        items = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet",
                               "data/nextqa", n=a.n, seed=a.seed)
        fps, mp, seek = 2.0, 128, False
    print(f"[eff] {len(items)} questions | budgets={budgets} keeps={keeps} "
          f"prune_layer={a.prune_layer}", flush=True)

    import torch
    from src.frontend import FrameEmbedder
    if a.runner == "llavaov":
        from src.llava_ov_runner import LlavaOVRunner
        runner = LlavaOVRunner(device="cuda", dtype=torch.bfloat16, attn_implementation="eager")
    else:
        from src.video_vlm import QwenVideoRunner
        runner = QwenVideoRunner(device="cuda", dtype=torch.bfloat16, attn_implementation="eager")
    embedder = FrameEmbedder(device="cuda")

    fout = open(os.path.join(a.out, "records.jsonl"), "w")
    t0 = time.time(); n_done = 0
    for qi, it in enumerate(items):
        try:
            frames, _ = decode_video(it["video_path"], target_fps=fps, max_frames=mp,
                                     long_side=320, seek=seek)
        except Exception:
            continue
        T = len(frames)
        if T < 2:
            continue
        emb = embedder.embed(frames)
        ctx = {"T": T, "motion": motion_energy(frames), "drift": embedder.drift(emb),
               "emb": emb,
               "query_emb": embedder.embed_text(it["question"] + " " + " ".join(it["options"]))[0]}

        def run(method, K, pol, fastv=None):
            idx = P.select(pol, ctx, K)
            r = runner.answer_mc([frames[i] for i in idx], it["question"], it["options"],
                                 gold_idx=it["gold"], max_pixels=max_pixels, fastv=fastv)
            rec = dict(qid=str(it["qid"]), video_id=it["video_id"], method=method,
                       K=K, correct=int(r.correct), vis_tokens=r.vision_tokens,
                       seq_full=r.extra.get("seq_full"), keep_ratio=(fastv[1] if fastv else 1.0),
                       prune_layer=(fastv[0] if fastv else None))
            fout.write(json.dumps(rec) + "\n")

        for K in budgets:                                  # frame selection
            run("uniform", K, "uniform")
            run("relevance", K, "relevance")
        for kr in keeps:                                   # FastV token pruning (32 frames)
            run("fastv", Kbig, "uniform", fastv=(a.prune_layer, kr))
        for K in [budgets[len(budgets)//2], Kbig]:         # composition
            for kr in (0.25, 0.5):
                run("compose", K, "relevance", fastv=(a.prune_layer, kr))
        fout.flush(); n_done += 1
        if qi % 10 == 0:
            print(f"[{qi+1}/{len(items)}] done={n_done} t={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"[done] {n_done} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
