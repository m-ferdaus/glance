"""Run frame-selection policies on a video-QA benchmark across a budget sweep.

For each question we decode the candidate pool ONCE, compute the cheap front-end
signals (motion, embedding drift, CLIP embeddings) ONCE, then for every
(policy, K-budget) pair select K frames and ask the VLM. This amortizes the
front-end and makes the only thing that varies *which* frames each policy picks
at equal K. Records accuracy + actual vision-token cost (FLOPs proxy).

Usage:
  CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python eval/run_videoqa.py --n 200 --budgets 1,2,4,8,16,32 \
      --policies uniform,motion,diversity,hybrid --out results/nextqa_main
"""
from __future__ import annotations

import os
import sys
import json
import time
import zlib
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import decode_video, motion_energy, color_hist_drift
from src import policies as P
from eval.nextqa import load_nextqa_mc
from eval.egoschema import load_egoschema_mc
from eval.videomme import load_videomme_mc
from eval.mlvu import load_mlvu_mc

DATASETS = {
    "nextqa": dict(loader=load_nextqa_mc,
                   parquet="data/nextqa/MC/test-00000-of-00001.parquet",
                   video_dir="data/nextqa"),
    "egoschema": dict(loader=load_egoschema_mc,
                      parquet="data/egoschema/Subset/test-00000-of-00001.parquet",
                      video_dir="data/egoschema"),
    "videomme": dict(loader=load_videomme_mc,
                     parquet="data/videomme/videomme/test-00000-of-00001.parquet",
                     video_dir="data/videomme"),
    "mlvu": dict(loader=load_mlvu_mc,
                 parquet="data/mlvu_dev/mlvu/test-00000-of-00001.parquet",
                 video_dir="data/mlvu_dev"),
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nextqa", choices=list(DATASETS))
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--video_dir", default=None)
    ap.add_argument("--durations", default=None, help="videomme: short,medium,long")
    ap.add_argument("--groups", default=None, help="videomme: localizable,holistic")
    ap.add_argument("--task_types", default=None, help="mlvu: needle,count,...")
    ap.add_argument("--seek", action="store_true", help="seek-decode (long videos)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--types", default=None, help="comma list of groups/types, e.g. causal,temporal")
    ap.add_argument("--budgets", default="1,2,4,8,16,32")
    ap.add_argument("--policies", default="uniform,motion,diversity,hybrid,relevance,relevance_div")
    ap.add_argument("--pool_fps", type=float, default=2.0)
    ap.add_argument("--max_pool", type=int, default=128)
    ap.add_argument("--max_pixels_tokens", type=int, default=144,
                    help="per-frame vision-token cap (max_pixels = tokens*28*28)")
    ap.add_argument("--no_emb", action="store_true", help="skip CLIP front-end (motion/color only)")
    ap.add_argument("--ctrl_ckpt", default=None, help="checkpoint for the learned 'learned' policy")
    ap.add_argument("--selector_ckpt", default=None, help="checkpoint for the 'trained' selector")
    ap.add_argument("--adaptive_tau", type=float, default=2.0, help="peakedness threshold for 'adaptive'")
    ap.add_argument("--encoder", default="openai/clip-vit-large-patch14",
                    help="frozen front-end scorer (sensitivity to the encoder)")
    ap.add_argument("--fe_res", type=int, default=112,
                    help="front-end input resolution (sensitivity knob)")
    ap.add_argument("--shard", default=None,
                    help="i/N: keep items[i::N]. Union over i covers the same set, so\n                          shards of one run can be merged and stay item-matched.")
    ap.add_argument("--out", default="results/nextqa_main")
    ap.add_argument("--limit_decode_sec", type=float, default=0)
    return ap.parse_args()


def main():
    a = parse_args()
    budgets = [int(x) for x in a.budgets.split(",")]
    pols = a.policies.split(",")
    types = a.types.split(",") if a.types else None
    max_pixels = a.max_pixels_tokens * 28 * 28

    os.makedirs(a.out, exist_ok=True)
    ds = DATASETS[a.dataset]
    parquet = a.parquet or ds["parquet"]
    video_dir = a.video_dir or ds["video_dir"]
    if a.dataset == "nextqa":
        items = ds["loader"](parquet, video_dir, n=a.n, seed=a.seed, types=types)
    elif a.dataset == "videomme":
        items = ds["loader"](parquet, video_dir, n=a.n, seed=a.seed,
                             durations=a.durations.split(",") if a.durations else None,
                             groups=a.groups.split(",") if a.groups else None)
    elif a.dataset == "mlvu":
        items = ds["loader"](parquet, video_dir, n=a.n, seed=a.seed,
                             task_types=a.task_types.split(",") if a.task_types else None)
    else:
        items = ds["loader"](parquet, video_dir, n=a.n, seed=a.seed)
    if a.shard:
        i, N = (int(x) for x in a.shard.split("/"))
        items = items[i::N]
        print(f"[shard] {i}/{N} -> {len(items)} questions", flush=True)
    print(f"[data] {len(items)} questions | policies={pols} budgets={budgets} "
          f"| max_pixels_tokens={a.max_pixels_tokens}", flush=True)
    if not items:
        print("[data] no items (videos not extracted yet?)", flush=True)
        return

    import torch
    from src.video_vlm import QwenVideoRunner
    runner = QwenVideoRunner(device="cuda")
    ctrl = None
    if "learned" in pols:
        from src.glance_controller import GlanceController
        ctrl = GlanceController()
        if a.ctrl_ckpt:
            ctrl.load_state_dict(torch.load(a.ctrl_ckpt, map_location="cpu"))
        ctrl.eval()
    selector = None
    if "trained" in pols:
        from src.trained_selector import TrainedSelector
        selector = TrainedSelector(a.selector_ckpt, device="cpu")
    embedder = None
    if not a.no_emb:
        from src.frontend import FrameEmbedder
        embedder = FrameEmbedder(model_id=a.encoder, device="cuda", image_size=a.fe_res)

    rec_path = os.path.join(a.out, "records.jsonl")
    fout = open(rec_path, "w")
    t0 = time.time()
    n_done = 0
    for qi, it in enumerate(items):
        try:
            frames, ts = decode_video(it["video_path"], target_fps=a.pool_fps,
                                      max_frames=a.max_pool, long_side=320, seek=a.seek)
        except Exception as e:
            print(f"[skip] {it['video_id']}: decode err {e}", flush=True)
            continue
        T = len(frames)
        if T == 0:
            continue
        motion = motion_energy(frames)
        if embedder is not None:
            emb = embedder.embed(frames)
            drift = embedder.drift(emb)
            # question-conditioned signal: CLIP text embedding of question (+options)
            qtext = it["question"] + " " + " ".join(it["options"])
            query_emb = embedder.embed_text(qtext)[0]
        else:
            emb = None
            drift = color_hist_drift(frames)
            query_emb = None
        ctx = {"T": T, "motion": motion, "drift": drift, "emb": emb,
               "query_emb": query_emb,
               # stable per-question draw for the random baseline
               "rng_seed": zlib.crc32(f"{it['video_id']}:{it['qid']}".encode())}
        peak = P.relevance_peakedness(ctx)

        # The VLM's answer depends only on (question, frames), so policies that
        # pick the SAME frame indices (the AKS threshold family at low K, every
        # top-relevance rule at K=1) share one forward pass. Pure caching: each
        # policy's record is identical to what a separate forward would write.
        vlm_cache = {}
        for K in budgets:
            for pol in pols:
                tiers = None
                if pol == "learned":
                    idx = ctrl.select_score(ctx, K, device="cpu")   # budget-matched top-K by learned score
                elif pol == "learned_adaptive":
                    idx = ctrl.select(ctx, budget=K, device="cpu")  # streaming skip/glance (adaptive count)
                elif pol == "trained":
                    idx = selector.select(ctx, K)                   # SeViLA-style trained selector
                elif pol == "adaptive":
                    idx = P.select(pol, ctx, K, tau=a.adaptive_tau)
                elif pol == "qframe":
                    # multi-resolution: the budget is in TOKENS, not frames
                    idx, tiers = P.select_qframe(ctx, K)
                else:
                    idx = P.select(pol, ctx, K)
                tiers = tiers if pol == "qframe" else None
                sel = [frames[i] for i in idx]
                if tiers is not None:
                    r = runner.answer_mc_multires(
                        sel, tiers, it["question"], it["options"],
                        gold_idx=it["gold"], base_tokens=a.max_pixels_tokens)
                else:
                    ck = tuple(int(i) for i in idx)
                    if ck not in vlm_cache:
                        vlm_cache[ck] = runner.answer_mc(sel, it["question"], it["options"],
                                                         gold_idx=it["gold"], max_pixels=max_pixels)
                    r = vlm_cache[ck]
                fout.write(json.dumps(dict(
                    qid=it["qid"], video_id=it["video_id"], qtype=it["qtype"],
                    group=it["group"], gold=it["gold"], pool_T=T,
                    policy=pol, budget=K, pred=r.pred, correct=r.correct,
                    n_frames=r.n_frames, vision_tokens=r.vision_tokens,
                    peakedness=peak,
                    sel_idx=[int(i) for i in idx])) + "\n")
        fout.flush()
        n_done += 1
        if qi % 10 == 0 or qi == len(items) - 1:
            dt = time.time() - t0
            print(f"[{qi+1}/{len(items)}] done={n_done} T={T} "
                  f"elapsed={dt:.0f}s ({dt/max(n_done,1):.1f}s/q)", flush=True)
        if a.limit_decode_sec and (time.time() - t0) > a.limit_decode_sec:
            print("[stop] time limit", flush=True)
            break
    fout.close()

    summarize(rec_path, os.path.join(a.out, "summary.json"), pols, budgets)
    print(f"[done] {n_done} questions in {time.time()-t0:.0f}s -> {a.out}", flush=True)


def summarize(rec_path, out_path, pols, budgets):
    rows = [json.loads(l) for l in open(rec_path)]
    summ = {"by_policy_budget": {}, "n_questions": len({r["qid"] for r in rows})}
    for pol in pols:
        for K in budgets:
            sub = [r for r in rows if r["policy"] == pol and r["budget"] == K]
            if not sub:
                continue
            acc = float(np.mean([r["correct"] for r in sub]))
            vt = float(np.mean([r["vision_tokens"] for r in sub]))
            summ["by_policy_budget"][f"{pol}@{K}"] = dict(
                acc=acc, mean_vision_tokens=vt, n=len(sub))
    with open(out_path, "w") as f:
        json.dump(summ, f, indent=2)
    # pretty print
    print("\n=== accuracy by policy x budget ===")
    header = "policy   " + "".join(f"{('K='+str(K)):>9}" for K in budgets)
    print(header)
    for pol in pols:
        line = f"{pol:<9}"
        for K in budgets:
            k = f"{pol}@{K}"
            line += f"{summ['by_policy_budget'].get(k,{}).get('acc',float('nan')):>9.3f}"
        print(line)


if __name__ == "__main__":
    main()
