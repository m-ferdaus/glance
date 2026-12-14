"""MEASURED FRAME-DECODE COST — the term the vision-token / FLOPs axis omits.

A selection policy that ranks a pool of T candidate frames has to *decode* all T
of them, even when it only encodes K << T. Uniform sampling at budget K, by
contrast, knows its K indices in advance and can decode exactly those K frames
(by seeking, or by a single sequential pass that keeps only K). So there is a
real cost asymmetry that a vision-token count cannot see. This script measures
it directly, on the same videos and with the same decoder settings the
experiments use, and writes an end-to-end latency budget:

    total(policy, K) = decode + front-end (CLIP, pool only) + VLM(K)

For every dataset we time:
  pool_seq   sequential decode of the whole T-frame candidate pool (what any
             selection policy must pay)
  pool_seek  the same pool via per-frame seeking (used for long videos)
  topk_seek  seeking to exactly K frames (what uniform can pay instead)
  topk_seq   one sequential pass keeping only K frames (often cheaper than
             seeking on short files; we credit uniform with the MINIMUM of the
             two, so the baseline is charged as little as possible)

Run: CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       python scripts/measure_decode.py --out results/decode_cost
"""
from __future__ import annotations

import os
import sys
import json
import time
import argparse

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2

from src.video_io import decode_video, _pool_indices, motion_energy


def _resize(fr, long_side):
    h, w = fr.shape[:2]
    s = long_side / max(h, w)
    if s < 1.0:
        fr = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return fr


def decode_indices(path, idx, long_side=320, mode="seq"):
    """Decode exactly the frames at `idx`. mode='seq' = one sequential pass that
    keeps only the wanted frames; mode='seek' = CAP_PROP_POS_FRAMES per frame."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(path)
    out = []
    if mode == "seek":
        for fi in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, fr = cap.read()
            if ok:
                out.append(_resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), long_side))
    else:
        want = set(int(i) for i in idx)
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i in want:
                out.append(_resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), long_side))
                if len(out) == len(want):
                    break
            i += 1
    cap.release()
    return out


def video_meta(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return fps, n


def timed(fn, n=3):
    ts = []
    for _ in range(n):
        t0 = time.time()
        fn()
        ts.append(time.time() - t0)
    return float(np.median(ts))


def bench_dataset(name, paths, pool_fps, max_pool, budgets, long_side=320, reps=3):
    """Returns per-video timings for pool decode and for K-frame decode."""
    rows = []
    for p in paths:
        try:
            fps, n_total = video_meta(p)
            if n_total <= 0:
                continue
            pool_idx = _pool_indices(n_total, fps, pool_fps, max_pool)
            T = len(pool_idx)
            if T < 8:
                continue
            r = dict(video=os.path.basename(str(p)), n_total=int(n_total),
                     src_fps=float(fps), T=int(T),
                     dur_s=float(n_total / max(fps, 1e-6)))
            r["pool_seq_ms"] = timed(lambda: decode_indices(p, pool_idx, long_side, "seq"), reps) * 1e3
            r["pool_seek_ms"] = timed(lambda: decode_indices(p, pool_idx, long_side, "seek"), reps) * 1e3
            # cheap CPU front-end signal on the decoded pool (motion energy)
            fr = decode_indices(p, pool_idx, long_side, "seq")
            r["motion_ms"] = timed(lambda: motion_energy(fr), reps) * 1e3
            for K in budgets:
                if K >= T:
                    continue
                k_idx = np.unique(pool_idx[np.linspace(0, T - 1, K).round().astype(int)])
                r[f"k{K}_seq_ms"] = timed(lambda: decode_indices(p, k_idx, long_side, "seq"), reps) * 1e3
                r[f"k{K}_seek_ms"] = timed(lambda: decode_indices(p, k_idx, long_side, "seek"), reps) * 1e3
            rows.append(r)
            print(f"  [{name}] {r['video'][:40]:42s} dur={r['dur_s']:6.1f}s T={T:4d} "
                  f"pool_seq={r['pool_seq_ms']:8.1f}ms pool_seek={r['pool_seek_ms']:8.1f}ms",
                  flush=True)
        except Exception as e:
            print(f"  [skip] {p}: {e}", flush=True)
    return rows


def summarize(rows, budgets):
    """Per-video min over decode strategies; uniform gets the cheapest way to
    obtain K frames, selection gets the cheapest way to obtain the whole pool."""
    if not rows:
        return {}
    out = {"n_videos": len(rows),
           "mean_T": float(np.mean([r["T"] for r in rows])),
           "mean_dur_s": float(np.mean([r["dur_s"] for r in rows])),
           "pool_ms": float(np.mean([min(r["pool_seq_ms"], r["pool_seek_ms"]) for r in rows])),
           "pool_seq_ms": float(np.mean([r["pool_seq_ms"] for r in rows])),
           "pool_seek_ms": float(np.mean([r["pool_seek_ms"] for r in rows])),
           "motion_ms": float(np.mean([r["motion_ms"] for r in rows]))}
    out["pool_ms_per_frame"] = out["pool_ms"] / max(out["mean_T"], 1)
    for K in budgets:
        v = [min(r[f"k{K}_seq_ms"], r[f"k{K}_seek_ms"]) for r in rows if f"k{K}_seq_ms" in r]
        if v:
            out[f"k{K}_ms"] = float(np.mean(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/decode_cost")
    ap.add_argument("--n_videos", type=int, default=12)
    ap.add_argument("--budgets", default="1,2,3,4,6,8,12,16,24,32")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--vlm", action="store_true", help="also time the VLM + CLIP front-end")
    ap.add_argument("--datasets", default="nextqa,videomme,mlvu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    budgets = [int(x) for x in a.budgets.split(",")]
    want = set(a.datasets.split(","))
    res = {}

    if "nextqa" in want:
      from eval.nextqa import load_nextqa_mc
      nx = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet", "data/nextqa",
                          n=a.n_videos, seed=1)
      print("[nextqa] pool = 2 fps, cap 128")
      res["nextqa"] = summarize(
          bench_dataset("nextqa", [it["video_path"] for it in nx], 2.0, 128, budgets,
                        reps=a.reps), budgets)

    if "videomme" in want:
     try:
        from eval.videomme import load_videomme_mc
        vm = load_videomme_mc("data/videomme/videomme/test-00000-of-00001.parquet",
                              "data/videomme", n=a.n_videos, seed=1,
                              durations=["medium", "long"], groups=["localizable"])
        print("[videomme] pool = 1 fps, cap 180 (long videos)")
        res["videomme"] = summarize(
            bench_dataset("videomme", [it["video_path"] for it in vm], 1.0, 180, budgets,
                          reps=max(1, a.reps - 2)), budgets)
     except Exception as e:
        print(f"[videomme] skipped: {e}")

    if "mlvu" in want:
     try:
        from eval.mlvu import load_mlvu_mc
        ml = load_mlvu_mc("data/mlvu_dev/mlvu/test-00000-of-00001.parquet", "data/mlvu_dev",
                          n=a.n_videos, seed=1, task_types=["needle"])
        print("[mlvu] pool = 1 fps, cap 180")
        res["mlvu"] = summarize(
            bench_dataset("mlvu", [it["video_path"] for it in ml], 1.0, 180, budgets,
                          reps=max(1, a.reps - 2)), budgets)
     except Exception as e:
        print(f"[mlvu] skipped: {e}")

    # the needle stream is 9 short NExT-QA clips concatenated: decoding the stream
    # means decoding every clip, so the per-stream cost is 9x the per-clip cost
    if "nextqa" in res:
        per_clip = res["nextqa"]
        n_clips = 9
        one_frame = per_clip.get("k1_ms", per_clip["pool_ms"] / per_clip["mean_T"])
        ns = {"n_clips": n_clips,
              "note": "9 NExT-QA clips; a pool of F frames per clip costs "
                      "9 x (cost of decoding F frames from one clip)"}
        # decode cost of the candidate pool at each pool density we evaluate
        for fpc in (3, 6, 12, 24):
            k = f"k{fpc}_ms"
            if k in per_clip:
                ns[f"pool_ms_fpc{fpc}"] = per_clip[k] * n_clips
                ns[f"T_fpc{fpc}"] = n_clips * fpc
        ns["T"] = n_clips * 24
        ns["pool_ms"] = ns.get("pool_ms_fpc24", per_clip["pool_ms"] * n_clips)
        # what the released code actually pays: it decodes each clip's full 2 fps
        # pool and then subsamples, which is an implementation inefficiency
        ns["pool_ms_asimplemented"] = per_clip["pool_ms"] * n_clips
        # uniform/random need only the K frames they will encode, spread over
        # at most min(K, n_clips) distinct files
        for K in budgets:
            ns[f"k{K}_ms"] = one_frame * min(K, n_clips) + \
                max(0, K - n_clips) * (one_frame * 0.15)
        res["needle_stream"] = ns

    if a.vlm and "nextqa" in want:
        import torch
        from src.video_vlm import QwenVideoRunner
        from src.frontend import FrameEmbedder
        runner = QwenVideoRunner(device="cuda", dtype=torch.float16, attn_implementation="sdpa")
        embedder = FrameEmbedder(device="cuda")
        fr, _ = decode_video(nx[0]["video_path"], target_fps=2.0, max_frames=128, long_side=320)
        MP = 144 * 28 * 28

        def gt(fn, n=5, warm=2):
            for _ in range(warm):
                fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(n):
                torch.cuda.synchronize(); t0 = time.time()
                fn(); torch.cuda.synchronize(); ts.append(time.time() - t0)
            return float(np.median(ts)) * 1e3

        vlm = {}
        for K in budgets:
            sel = [fr[i] for i in np.linspace(0, len(fr) - 1, min(K, len(fr))).round().astype(int)]
            vlm[K] = gt(lambda: runner.answer_mc(sel, nx[0]["question"], nx[0]["options"],
                                                 max_pixels=MP), n=3)
        clip_per_frame = {}
        for T in (32, 64, 128, 216):
            pool = (fr * ((T // len(fr)) + 1))[:T]
            clip_per_frame[T] = gt(lambda: embedder.embed(pool), n=3)
        res["gpu"] = {"vlm_ms": vlm, "clip_pool_ms": clip_per_frame,
                      "clip_text_ms": gt(lambda: embedder.embed_text("q"), n=5)}

    with open(os.path.join(a.out, "decode_cost.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("\n=== decode cost summary ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
