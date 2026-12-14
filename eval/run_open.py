"""OPEN-ENDED TRANSFER: does budgeted glancing still help when there are no options?

Every headline number in the paper is multiple-choice, and a reviewer rightly
asked whether the gain transfers to open-ended generation. Two things change at
once when the options are removed, and this script separates them:

  1. the TASK gets harder: the VLM must produce the answer string instead of
     ranking four letters, so we score token-F1 and containment against the gold
     option text rather than exact-letter accuracy;
  2. the POLICY gets weaker: \\method's relevance signal is CLIP similarity to the
     query text, which in the MC setting is "question + options". With no options
     the query is the QUESTION ALONE, which is a strictly less informative signal.

We therefore report question-only relevance (`relevance`, the honest open-ended
policy) against the same uniform grids at matched budget, and additionally an
MC-style oracle query (`relevance_qo=False`) to quantify what the option text was
worth. Uniform and random are unaffected by the change.

Run: CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \\
       python eval/run_open.py --dataset mlvu --n 200 --out results/open_mlvu
"""
from __future__ import annotations

import os, sys, json, time, zlib, re, string, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import decode_video, motion_energy
from src import policies as P
from eval.run_videoqa import DATASETS

_ART = {"a", "an", "the"}


def norm(s):
    s = s.lower()
    s = "".join(c for c in s if c not in string.punctuation)
    return [w for w in s.split() if w not in _ART]


def token_f1(pred, gold):
    p, g = norm(pred), norm(gold)
    if not p or not g:
        return float(p == g)
    common = {}
    for w in p:
        common[w] = min(p.count(w), g.count(w))
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


def contains(pred, gold):
    """Gold answer recovered in the free-form string (content words all present)."""
    g = set(norm(gold))
    return float(bool(g) and g.issubset(set(norm(pred))))


def best_of_distractors(pred, options, gold_idx):
    """Discriminative score: does the generation match the gold option better than
    any distractor? This is chance-calibrated (1/n) and comparable to MC accuracy."""
    f = [token_f1(pred, o) for o in options]
    return float(int(np.argmax(f)) == gold_idx)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mlvu", choices=list(DATASETS))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task_types", default=None)
    ap.add_argument("--groups", default=None)
    ap.add_argument("--durations", default=None)
    ap.add_argument("--types", default=None)
    ap.add_argument("--budgets", default="1,2,4,8,16,32")
    ap.add_argument("--policies", default="uniform,uniform_mid,random,relevance,relevance_div")
    ap.add_argument("--query_mode", default="both", choices=["qonly", "qopt", "both"],
                    help="text used for the relevance signal")
    ap.add_argument("--pool_fps", type=float, default=1.0)
    ap.add_argument("--max_pool", type=int, default=180)
    ap.add_argument("--max_pixels_tokens", type=int, default=144)
    ap.add_argument("--seek", action="store_true")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--out", default="results/open_mlvu")
    return ap.parse_args()


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    budgets = [int(x) for x in a.budgets.split(",")]
    pols = a.policies.split(",")
    max_pixels = a.max_pixels_tokens * 28 * 28
    ds = DATASETS[a.dataset]
    kw = dict(n=a.n, seed=a.seed)
    if a.dataset == "mlvu" and a.task_types:
        kw["task_types"] = a.task_types.split(",")
    if a.dataset == "videomme":
        if a.groups: kw["groups"] = a.groups.split(",")
        if a.durations: kw["durations"] = a.durations.split(",")
    if a.dataset == "nextqa" and a.types:
        kw["types"] = a.types.split(",")
    items = ds["loader"](ds["parquet"], ds["video_dir"], **kw)
    if a.shard:
        i, N = (int(x) for x in a.shard.split("/")); items = items[i::N]
    print(f"[open] {len(items)} questions | policies={pols} | budgets={budgets}", flush=True)

    from src.video_vlm import QwenVideoRunner
    from src.frontend import FrameEmbedder
    runner = QwenVideoRunner(device="cuda")
    embedder = FrameEmbedder(device="cuda")

    fout = open(os.path.join(a.out, "records.jsonl"), "w")
    t0 = time.time(); n_done = 0
    modes = ["qonly", "qopt"] if a.query_mode == "both" else [a.query_mode]
    for qi, it in enumerate(items):
        try:
            frames, _ = decode_video(it["video_path"], target_fps=a.pool_fps,
                                     max_frames=a.max_pool, long_side=320, seek=a.seek)
        except Exception as e:
            print(f"[skip] {it['video_id']}: {e}", flush=True); continue
        T = len(frames)
        if T == 0: continue
        gold = it["options"][it["gold"]]
        emb = embedder.embed(frames)
        qemb = {"qonly": embedder.embed_text(it["question"])[0],
                "qopt": embedder.embed_text(it["question"] + " " + " ".join(it["options"]))[0]}
        base = dict(T=T, motion=motion_energy(frames), drift=embedder.drift(emb), emb=emb,
                    rng_seed=zlib.crc32(f"{it['video_id']}:{it['qid']}".encode()))
        for K in budgets:
            for pol in pols:
                needs_q = pol.startswith("relevance")
                for m in (modes if needs_q else modes[:1]):
                    ctx = dict(base); ctx["query_emb"] = qemb[m]
                    idx = P.select(pol, ctx, K)
                    txt, vt = runner.answer_open([frames[i] for i in idx],
                                                 it["question"], max_pixels=max_pixels)
                    fout.write(json.dumps(dict(
                        qid=it["qid"], video_id=it["video_id"], qtype=it["qtype"],
                        group=it["group"], policy=pol, query_mode=m if needs_q else "na",
                        budget=K, pool_T=T, gen=txt, gold=gold,
                        f1=token_f1(txt, gold), hit=contains(txt, gold),
                        disc=best_of_distractors(txt, it["options"], it["gold"]),
                        vision_tokens=vt, sel_idx=[int(i) for i in idx])) + "\n")
        fout.flush(); n_done += 1
        if qi % 10 == 0:
            print(f"[{qi+1}/{len(items)}] done={n_done} T={T} t={time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"[done] {n_done} in {time.time()-t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
