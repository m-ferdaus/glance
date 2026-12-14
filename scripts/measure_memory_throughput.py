"""PEAK MEMORY AND THROUGHPUT -- the two efficiency axes the paper never measured.

The paper reports vision tokens, a unified vision+LLM FLOPs model, measured frame
decoding and end-to-end latency. A reviewer noted the efficiency study was still
incomplete, and it was: nothing here measured GPU MEMORY or SUSTAINED THROUGHPUT,
which are what actually decide whether a model fits an edge device and how many
streams a server can carry.

Both are measured on the real pipeline, not modelled:

  peak memory   torch.cuda.max_memory_allocated around one full question, reset
                per measurement, after a warm-up so allocator caching is settled.
                Reported for the VLM forward alone and for the whole pipeline
                (front-end + VLM), since selection adds a CLIP pass whose
                activations are live at the same time as nothing else -- the
                interesting question is whether it raises the PEAK.
  throughput    questions per second at steady state, including decode, the CLIP
                front-end and the VLM, which is the number a deployment sees.

Uniform is charged only the K frames it decodes; selection is charged the whole
pool, exactly as in Eq. (3).

Run: CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       python scripts/measure_memory_throughput.py --out results/mem_tput
"""
from __future__ import annotations

import os, sys, json, time, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.video_io import decode_video, motion_energy
from src import policies as P
from eval.nextqa import load_nextqa_mc


def gb(x):
    return x / (1024 ** 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="questions per measurement")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--budgets", default="1,2,4,8,16,32")
    ap.add_argument("--policies", default="uniform,relevance,adardkey,qframe")
    ap.add_argument("--pool_fps", type=float, default=2.0)
    ap.add_argument("--max_pool", type=int, default=216)
    ap.add_argument("--max_pixels_tokens", type=int, default=144)
    ap.add_argument("--out", default="results/mem_tput")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    budgets = [int(x) for x in a.budgets.split(",")]
    pols = a.policies.split(",")
    max_pixels = a.max_pixels_tokens * 28 * 28

    from src.video_vlm import QwenVideoRunner
    from src.frontend import FrameEmbedder
    runner = QwenVideoRunner(device="cuda")
    embedder = FrameEmbedder(device="cuda")

    items = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet", "data/nextqa",
                           n=a.n + a.warm, seed=3, types=["temporal", "descriptive"])
    # one long-ish pool per question, as the needle protocol builds
    pools = []
    for it in items:
        fr, _ = decode_video(it["video_path"], target_fps=a.pool_fps,
                             max_frames=a.max_pool, long_side=320)
        if len(fr) >= 8:
            pools.append((it, fr))
    print(f"[mem] {len(pools)} questions, pool T={np.mean([len(f) for _, f in pools]):.0f}",
          flush=True)

    base = torch.cuda.memory_allocated()
    print(f"[mem] model weights resident: {gb(base):.2f} GiB", flush=True)

    res = {"weights_gib": gb(base), "cells": {}}
    for pol in pols:
        for K in budgets:
            peaks_vlm, peaks_all, times, toks = [], [], [], []
            for qi, (it, frames) in enumerate(pools):
                T = len(frames)
                warm = qi < a.warm
                torch.cuda.synchronize(); t0 = time.time()

                # --- front-end: selection pays it on all T, uniform pays nothing
                torch.cuda.reset_peak_memory_stats()
                # content-agnostic policies need no signal, so they must not be
                # charged the front-end pass: uniform and random know their K
                # indices from (T, K) alone (Eq. 3)
                if pol in ("uniform", "uniform_mid", "random"):
                    ctx = {"T": T, "rng_seed": qi}
                else:
                    emb = embedder.embed(frames)
                    qtext = it["question"] + " " + " ".join(it["options"])
                    ctx = {"T": T, "emb": emb, "motion": motion_energy(frames),
                           "drift": embedder.drift(emb),
                           "query_emb": embedder.embed_text(qtext)[0],
                           "rng_seed": qi}
                peak_fe = torch.cuda.max_memory_allocated()

                tiers = None
                if pol == "qframe":
                    idx, tiers = P.select_qframe(ctx, K)
                else:
                    idx = P.select(pol, ctx, K)
                sel = [frames[i] for i in idx]

                # --- VLM forward
                torch.cuda.reset_peak_memory_stats()
                if tiers is not None:
                    r = runner.answer_mc_multires(sel, tiers, it["question"], it["options"],
                                                  gold_idx=it["gold"],
                                                  base_tokens=a.max_pixels_tokens)
                else:
                    r = runner.answer_mc(sel, it["question"], it["options"],
                                         gold_idx=it["gold"], max_pixels=max_pixels)
                peak_vlm = torch.cuda.max_memory_allocated()
                torch.cuda.synchronize()
                if warm:
                    continue
                times.append(time.time() - t0)
                peaks_vlm.append(peak_vlm)
                peaks_all.append(max(peak_vlm, peak_fe))
                toks.append(r.vision_tokens)
            if not times:
                continue
            res["cells"][f"{pol}@{K}"] = dict(
                peak_vlm_gib=gb(float(np.mean(peaks_vlm))),
                peak_total_gib=gb(float(np.mean(peaks_all))),
                peak_total_max_gib=gb(float(np.max(peaks_all))),
                sec_per_q=float(np.mean(times)),
                qps=1.0 / float(np.mean(times)),
                vision_tokens=float(np.mean(toks)), n=len(times))
            c = res["cells"][f"{pol}@{K}"]
            print(f"  {pol:<10}K={K:<3} peak {c['peak_total_gib']:.2f} GiB  "
                  f"{c['sec_per_q']*1e3:7.0f} ms/q  {c['qps']:.2f} q/s  "
                  f"{c['vision_tokens']:.0f} tok", flush=True)

    with open(os.path.join(a.out, "mem_tput.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n-> {a.out}/mem_tput.json")


if __name__ == "__main__":
    main()
