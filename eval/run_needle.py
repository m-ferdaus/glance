"""Needle-in-a-haystack LONG-STREAM protocol — the decisive test of the thesis.

We embed a NExT-QA clip (the "needle", whose localizable question we ask) inside
a long stream of DISTRACTOR clips (the "haystack"). The answer lives in a small
fraction (~1/(D+1)) of the stream. Uniform sampling must spend most of its budget
on irrelevant distractor frames; a question-conditioned glance policy should home
in on the needle and answer correctly at far lower budget.

Note this is BUDGETED PERCEPTION, not causal streaming: the whole pool is decoded
and scored before any frame is selected. The `relevance_causal` policy is the
single-pass, no-lookahead counterpart and measures what the causal constraint
costs; uniform and random already satisfy it.

BASELINES. Both content-agnostic controls are reported. Expected needle-recall is
K/T for ANY policy that cannot see where the needle is, so uniform AND random sit
on that chance line by construction and the recall claim must be read as a ratio
to K/T, not to uniform. They differ in variance, not mean: a grid of spacing T/K
is guaranteed to hit a contiguous needle of length L once K >= T/L, while a random
draw misses with probability C(T-L,K)/C(T,K) > 0 at every K.

We report accuracy-vs-budget, needle-recall, and needle hit-rate (P(>=1 needle
frame glanced)), the last being where the grid and the random draw come apart.

Run: CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       python eval/run_needle.py --n 200 --distractors 5 --budgets 1,2,4,8,16,32
"""
from __future__ import annotations

import os
import sys
import json
import time
import zlib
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
    ap.add_argument("--distractor_mode", default="random",
                    choices=["random", "similar", "hardq"],
                    help="random = uniformly from other videos (the original protocol); "
                         "similar = the D videos nearest the needle video in CLIP space "
                         "(semantically similar distractors); hardq = the D videos whose "
                         "content is most relevant to THIS question (adversarial for a "
                         "relevance-scored selector)")
    ap.add_argument("--encoder", default="openai/clip-vit-large-patch14",
                    help="frozen front-end scorer (sensitivity to the encoder)")
    ap.add_argument("--fe_res", type=int, default=112,
                    help="front-end input resolution (sensitivity knob)")
    ap.add_argument("--open", dest="open_ended", action="store_true",
                    help="open-ended mode: drop the options, generate a free-form "
                         "answer, and score token-F1 / discriminative match. The "
                         "relevance query becomes the QUESTION ALONE, so the "
                         "selector loses the option text too.")
    ap.add_argument("--vemb", default="results/video_emb")
    ap.add_argument("--out", default="results/needle")
    return ap.parse_args()


class _OpenResult:
    """Same surface as MCResult, for the open-ended branch. `correct` is the
    discriminative score (does the generation match the gold option better than
    any distractor), which is chance-calibrated at 1/n like MC accuracy."""

    def __init__(self, pred, correct, n_frames, vision_tokens, f1, hit, gold):
        self.pred, self.correct = pred, bool(correct)
        self.n_frames, self.vision_tokens = n_frames, vision_tokens
        self.f1, self.hit, self.gold = f1, hit, gold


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

    # per-video embeddings, for the hard-distractor modes
    VE = None
    if a.distractor_mode != "random":
        import glob as _glob
        vpaths, vembs = [], []
        for f in sorted(_glob.glob(os.path.join(a.vemb, "shard*.npz"))):
            z = np.load(f, allow_pickle=True)
            vpaths += list(z["paths"]); vembs.append(z["emb"])
        VE = (np.array(vpaths), np.concatenate(vembs, 0))
        print(f"[distractors] mode={a.distractor_mode}, {len(vpaths)} video embeddings", flush=True)

    from src.frontend import FrameEmbedder
    if "onevision" in a.model_id.lower():
        from src.llava_ov_runner import LlavaOVRunner
        runner = LlavaOVRunner(model_id=a.model_id, device="cuda")
    elif "llava-1.5" in a.model_id.lower():
        # a Llama/Vicuna-backbone answerer, so the model-agnostic claim is not
        # confined to one language-model family. Its 4096-token context holds only
        # ~6 frames at 576 vision tokens each, so it is run at low budgets only.
        from src.llava15_runner import Llava15Runner
        runner = Llava15Runner(model_id=a.model_id, device="cuda")
    else:
        from src.video_vlm import QwenVideoRunner
        runner = QwenVideoRunner(model_id=a.model_id, device="cuda")
    embedder = FrameEmbedder(model_id=a.encoder, device="cuda", image_size=a.fe_res)
    print(f"[model] {a.model_id}", flush=True)

    fout = open(os.path.join(a.out, "records.jsonl"), "w")
    t0 = time.time()
    n_done = 0
    for qi, it in enumerate(needles):
        needle_frames = sample_clip(it["video_path"], a.pool_fps, a.frames_per_clip)
        min_ok = min(4, a.frames_per_clip)
        if len(needle_frames) < min_ok:
            continue
        # pick distractor videos != needle
        if VE is None:
            ds = [p for p in distractor_pool if p != it["video_path"]]
            rng.shuffle(ds)
            chosen_d = ds[: a.distractors]
        else:
            VP, VEmb = VE
            keep = VP != it["video_path"]
            if a.distractor_mode == "similar":
                j = np.where(VP == it["video_path"])[0]
                if len(j) == 0:                       # needle video not embedded
                    ds = [p for p in distractor_pool if p != it["video_path"]]
                    rng.shuffle(ds); chosen_d = ds[: a.distractors]
                else:
                    sim = VEmb @ VEmb[j[0]]
                    sim[~keep] = -2
                    chosen_d = list(VP[np.argsort(-sim)[: a.distractors]])
            else:                                      # hardq: closest to the QUESTION
                qtxt = it["question"] + " " + " ".join(it["options"])
                qv = embedder.embed_text(qtxt)[0]
                qv = qv / (np.linalg.norm(qv) + 1e-8)
                sim = VEmb @ qv
                sim[~keep] = -2
                chosen_d = list(VP[np.argsort(-sim)[: a.distractors]])
        clips = [sample_clip(p, a.pool_fps, a.frames_per_clip) for p in chosen_d]
        clips = [c for c in clips if len(c) >= min_ok]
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
        qtext = it["question"] if a.open_ended else \
            it["question"] + " " + " ".join(it["options"])
        query_emb = embedder.embed_text(qtext)[0]
        ctx = {"T": T, "motion": motion_energy(pool), "drift": drift,
               "emb": emb, "query_emb": query_emb,
               # stable per-question stream for the random baseline
               "rng_seed": zlib.crc32(f"{it['video_id']}:{it['qid']}".encode())}

        for K in budgets:
            for pol in pols:
                # any multi-resolution policy returns (indices, per-frame tiers):
                # its budget is in TOKENS, not frames
                if pol == "qframe":
                    idx, tiers = P.select_qframe(ctx, K)
                else:
                    sel = P.select(pol, ctx, K)
                    idx, tiers = sel if isinstance(sel, tuple) else (sel, None)
                sel = [pool[i] for i in idx]
                if tiers is not None:
                    r = runner.answer_mc_multires(
                        sel, tiers, it["question"], it["options"],
                        gold_idx=it["gold"], base_tokens=a.max_pixels_tokens)
                elif a.open_ended:
                    from eval.run_open import token_f1, contains, best_of_distractors
                    txt, vt = runner.answer_open(sel, it["question"],
                                                 max_pixels=max_pixels)
                    gold = it["options"][it["gold"]]
                    r = _OpenResult(pred=txt, correct=best_of_distractors(
                        txt, it["options"], it["gold"]), n_frames=len(sel),
                        vision_tokens=vt, f1=token_f1(txt, gold),
                        hit=contains(txt, gold), gold=gold)
                else:
                    r = runner.answer_mc(sel, it["question"], it["options"],
                                         gold_idx=it["gold"], max_pixels=max_pixels)
                # unique frames: BOLT may encode one frame twice, which must not
                # count twice towards recall (a no-op for every other policy)
                needle_hits = int(mask[np.unique(np.asarray(idx, int))].sum())
                fout.write(json.dumps(dict(
                    qid=it["qid"], video_id=it["video_id"], qtype=it["qtype"],
                    group=it["group"], policy=pol, budget=K, pred=r.pred,
                    correct=r.correct, n_frames=r.n_frames,
                    f1=getattr(r, "f1", None), open_hit=getattr(r, "hit", None),
                    gold=getattr(r, "gold", None),
                    vision_tokens=r.vision_tokens, pool_T=T,
                    needle_frac=float(mask.mean()),
                    needle_hits=needle_hits,
                    needle_hit=int(needle_hits > 0),
                    needle_recall=needle_hits / max(1, int(mask.sum())),
                    needle_precision=needle_hits / max(1, len(idx)),
                    sel_idx=[int(i) for i in idx])) + "\n")
        fout.flush()
        n_done += 1
        if qi % 10 == 0:
            print(f"[{qi+1}/{len(needles)}] done={n_done} T={T} "
                  f"needle_frac={mask.mean():.2f} t={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"[done] {n_done} needles in {time.time()-t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
