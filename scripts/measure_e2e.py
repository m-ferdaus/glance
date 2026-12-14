"""DIRECT END-TO-END TIMING (camera-ready, round-2 reviews).

Fig. 3 and Table S3 ADD separately measured components (pool decode, CLIP
front-end, VLM forward), and for the needle stream the decode term was composed
from per-clip NExT-QA measurements (with an extrapolation for K > 9 frames). A
reviewer asked whether the figure times the full pipeline or combines separately
measured costs. This script answers by timing the whole pipeline in one go, per
question and budget, and, in the same loop and under the same host conditions,
each component alone, so the additive model can be checked directly.

Pipelines, per question and budget K (wall clock, GPU synchronised):
  select   open the source file(s) -> decode the T-frame candidate pool -> CLIP
           embed pool + query -> rank (GLANCE-rel; every rule costs < 0.7% of a
           VLM forward, Supp.) -> VLM forward on the K chosen frames
  uniform  open the source file(s) -> decode ONLY the K grid frames -> VLM forward

Decoding is exactly the experiments' path: OpenCV VideoCapture with its FFmpeg
backend on the CPU, frames converted to RGB and resized to a 320-px long side.
Two decode strategies are timed for every frame set, as in measure_decode.py: a
sequential pass that keeps only the wanted frames (it decodes EVERY frame up to the
last one kept), and per-frame seeking (CAP_PROP_POS_FRAMES, which FFmpeg serves by
jumping to the preceding keyframe and decoding forward). Either way the reference
frames a compressed stream needs are decoded and timed; nothing assumes that
decoding K frames costs K frame-decodes. Each pipeline is reported with the
cheaper strategy, chosen per dataset, and with both.

Run: CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       python scripts/measure_e2e.py --out results/e2e_timing
"""
from __future__ import annotations

import os, sys, json, time, random, argparse, platform

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import torch

from src.video_io import _pool_indices
from src import policies as P

LONG_SIDE = 320
MAXPIX = 144 * 28 * 28


def _rgb(fr):
    fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    h, w = fr.shape[:2]
    s = LONG_SIDE / max(h, w)
    if s < 1.0:
        fr = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return fr


def meta(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return fps, n


def decode(path, idx, mode):
    """Decode exactly the source frames `idx` of one file (sorted, unique)."""
    cap = cv2.VideoCapture(str(path))
    out = []
    if mode == "seek":
        for fi in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, fr = cap.read()
            if ok:
                out.append(_rgb(fr))
    else:
        want, i = set(int(x) for x in idx), 0
        while len(out) < len(want):
            ok, fr = cap.read()
            if not ok:
                break
            if i in want:
                out.append(_rgb(fr))
            i += 1
    cap.release()
    return out


def decode_set(files, mode):
    """files: list of (path, source-frame indices). Returns frames in order."""
    frames = []
    for path, idx in files:
        frames += decode(path, sorted(set(int(i) for i in idx)), mode)
    return frames


# ------------------------------------------------------------------ question sets
def needle_items(n, seed=0, distractors=8, fpc=24):
    """The seed-0 needle streams of the paper, rebuilt with run_needle.py's own
    RNG sequence, as lists of (file, source-frame indices) per clip."""
    from eval.nextqa import load_nextqa_mc
    items = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet", "data/nextqa",
                           n=None, seed=seed, types=["temporal", "descriptive"])
    rng = random.Random(seed)
    rng.shuffle(items)
    pool_paths = [it["video_path"] for it in items]
    out = []
    for it in items[:n]:
        def clip(path):
            fps, nt = meta(path)
            pidx = _pool_indices(nt, fps, 2.0, 256)
            if len(pidx) > fpc:
                pidx = pidx[np.linspace(0, len(pidx) - 1, fpc).round().astype(int)]
            return (path, pidx)
        nd = clip(it["video_path"])
        if len(nd[1]) < 4:
            continue
        ds = [p for p in pool_paths if p != it["video_path"]]
        rng.shuffle(ds)
        clips = [clip(p) for p in ds[:distractors]]
        clips = [c for c in clips if len(c[1]) >= 4]
        pos = rng.randint(0, len(clips))
        clips.insert(pos, nd)
        out.append(dict(q=it, files=clips))
    return out


def videomme_items(n, seed=0):
    from eval.videomme import load_videomme_mc
    items = load_videomme_mc("data/videomme/videomme/test-00000-of-00001.parquet",
                             "data/videomme", n=n, seed=seed,
                             durations=["medium", "long"], groups=["localizable"])
    out = []
    for it in items:
        fps, nt = meta(it["video_path"])
        if nt <= 0:
            continue
        out.append(dict(q=it, files=[(it["video_path"], _pool_indices(nt, fps, 1.0, 180))]))
    return out


def grid_files(files, K):
    """The endpoint uniform grid over the concatenated pool, mapped back to files."""
    T = sum(len(ix) for _, ix in files)
    g = P.select_uniform({"T": T}, K)
    out, off = [], 0
    for path, ix in files:
        loc = [int(ix[j - off]) for j in g if off <= j < off + len(ix)]
        if loc:
            out.append((path, loc))
        off += len(ix)
    return out


# ------------------------------------------------------------------ timing
def sync():
    torch.cuda.synchronize()


def clock(fn):
    sync(); t0 = time.perf_counter()
    r = fn()
    sync()
    return r, (time.perf_counter() - t0) * 1e3


def run(dataset, items, budgets, runner, emb, pool_mode, k_modes):
    rows = []
    for qi, rec in enumerate(items):
        it, files = rec["q"], rec["files"]
        qtext = it["question"] + " " + " ".join(it["options"])
        # ---- components alone, under the same conditions. The pool is credited
        # with the cheaper decode strategy for this question's files, exactly as the
        # grid is, and the direct pipeline below then uses that strategy.
        _, t_seq = clock(lambda: decode_set(files, "seq"))
        pool, t_seek = clock(lambda: decode_set(files, "seek"))
        pm = "seq" if t_seq <= t_seek else "seek"
        t_dec = min(t_seq, t_seek)
        T = len(pool)
        (e, qv), t_fe = clock(lambda: (emb.embed(pool), emb.embed_text(qtext)[0]))
        ctx = {"T": T, "emb": e, "query_emb": qv}
        for K in budgets:
            row = dict(dataset=dataset, q=qi, K=K, T=T, pool_dec_ms=t_dec, fe_ms=t_fe,
                       pool_seq_ms=t_seq, pool_seek_ms=t_seek, pool_mode=pm)
            idx = P.select("relevance", ctx, K)
            _, row["vlm_sel_ms"] = clock(lambda: runner.answer_mc(
                [pool[i] for i in idx], it["question"], it["options"], max_pixels=MAXPIX))
            gf = grid_files(files, K)
            for m in k_modes:
                fr, row[f"grid_dec_{m}_ms"] = clock(lambda: decode_set(gf, m))
            _, row["vlm_uni_ms"] = clock(lambda: runner.answer_mc(
                fr, it["question"], it["options"], max_pixels=MAXPIX))

            # ---- the whole pipeline in one go: selection
            def full_select():
                pl = decode_set(files, pm)
                ee, qq = emb.embed(pl), emb.embed_text(qtext)[0]
                ix = P.select("relevance", {"T": len(pl), "emb": ee, "query_emb": qq}, K)
                return runner.answer_mc([pl[i] for i in ix], it["question"], it["options"],
                                        max_pixels=MAXPIX)
            _, row["e2e_sel_ms"] = clock(full_select)

            # ---- the whole pipeline in one go: uniform, each decode strategy
            for m in k_modes:
                def full_uni():
                    f2 = decode_set(grid_files(files, K), m)
                    return runner.answer_mc(f2, it["question"], it["options"], max_pixels=MAXPIX)
                _, row[f"e2e_uni_{m}_ms"] = clock(full_uni)
            rows.append(row)
        print(f"  [{dataset}] {qi + 1}/{len(items)} T={T} dec={t_dec:.0f}ms fe={t_fe:.0f}ms "
              f"e2e_sel(K=2)={[r['e2e_sel_ms'] for r in rows if r['q'] == qi and r['K'] == 2]}",
              flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e2e_timing")
    ap.add_argument("--n_needle", type=int, default=30)
    ap.add_argument("--n_vmme", type=int, default=20)
    ap.add_argument("--budgets", default="1,2,4,8,16,32")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    budgets = [int(x) for x in a.budgets.split(",")]

    from src.video_vlm import QwenVideoRunner
    from src.frontend import FrameEmbedder
    runner = QwenVideoRunner(device="cuda")
    emb = FrameEmbedder(device="cuda", image_size=112)
    env = dict(gpu=torch.cuda.get_device_name(0), cpu=platform.processor() or platform.machine(),
               opencv=cv2.__version__, torch=torch.__version__,
               threads=cv2.getNumThreads(), load_start=os.getloadavg())

    nd = needle_items(a.n_needle)
    vm = videomme_items(a.n_vmme)
    # warm-up: one full pass, discarded
    run("warmup", nd[:1], [2], runner, emb, "seq", ["seq"])

    rows = []
    # needle clips are short: the experiments decode them sequentially; Video-MME
    # files are long: the experiments seek. Both strategies are timed for the grid.
    rows += run("needle", nd, budgets, runner, emb, "seq", ["seq", "seek"])
    # a sequential pass to the last grid frame of an 18-minute file decodes almost the
    # whole video and is never the cheaper strategy there (Table S3), so the grid on
    # Video-MME is timed with seeking only
    rows += run("videomme", vm, budgets, runner, emb, "seek", ["seek"])
    env["load_end"] = os.getloadavg()
    json.dump(dict(env=env, rows=rows), open(os.path.join(a.out, "e2e.json"), "w"), indent=1)

    print("\n=== direct end-to-end vs sum of components (mean ms) ===")
    for ds in ("needle", "videomme"):
        print(f"[{ds}]")
        for K in budgets:
            R = [r for r in rows if r["dataset"] == ds and r["K"] == K]
            if not R:
                continue
            m = lambda k: float(np.mean([r[k] for r in R]))
            sel_sum = m("pool_dec_ms") + m("fe_ms") + m("vlm_sel_ms")
            ug = min([s_ for s_ in ("seq", "seek") if f"e2e_uni_{s_}_ms" in R[0]], key=lambda s: m(f"e2e_uni_{s}_ms"))
            uni_sum = m(f"grid_dec_{ug}_ms") + m("vlm_uni_ms")
            print(f"  K={K:>2}  select e2e {m('e2e_sel_ms'):7.0f} sum {sel_sum:7.0f} "
                  f"({m('e2e_sel_ms') / sel_sum:.2f}x) | uniform[{ug}] e2e "
                  f"{m(f'e2e_uni_{ug}_ms'):6.0f} sum {uni_sum:6.0f} | "
                  f"select/uniform {m('e2e_sel_ms') / m(f'e2e_uni_{ug}_ms'):.1f}x")


if __name__ == "__main__":
    main()
