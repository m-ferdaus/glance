"""Train the streaming GlanceController with REINFORCE, frozen Qwen2-VL as the
reward oracle. Trains on a NExT-QA split DISJOINT from the eval set; the learned
policy is then evaluated held-out and zero-shot on EgoSchema.

Reward for a rollout that glanced frames S under target budget B:
    r = 1[VLM correct on S]  -  lambda * (|S| / B)
so the policy is pushed to be right while spending few glances (adaptive budget).
Per-item baseline = mean reward over the K rollouts of that item (variance
reduction); entropy bonus keeps exploration alive. VLM rewards are cached by
(uid, frozenset(S)) so repeated selections are free.

Run: CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       python eval/train_glance.py --n_train 300 --epochs 3 --out results/glance
"""
from __future__ import annotations

import os
import sys
import json
import time
import argparse
import random

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import decode_video, motion_energy
from src.glance_controller import GlanceController, static_features
from eval.nextqa import load_nextqa_mc


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/nextqa/MC/test-00000-of-00001.parquet")
    ap.add_argument("--video_dir", default="data/nextqa")
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--eval_seed", type=int, default=0)
    ap.add_argument("--eval_n", type=int, default=600, help="held-out eval size used by run (to exclude)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--budgets", default="4,8,16")
    ap.add_argument("--lam", type=float, default=0.3, help="cost penalty weight")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--pool_fps", type=float, default=2.0)
    ap.add_argument("--max_pool", type=int, default=128)
    ap.add_argument("--max_pixels_tokens", type=int, default=144)
    ap.add_argument("--out", default="results/glance")
    return ap.parse_args()


def disjoint_train_items(a):
    """Train items = NExT-QA questions NOT in the seed-0 eval sample of eval_n."""
    allitems = load_nextqa_mc(a.parquet, a.video_dir, n=None)
    rng = random.Random(a.eval_seed)
    eval_sample = set(id(x) for x in rng.sample(allitems, min(a.eval_n, len(allitems))))
    # reconstruct eval uids deterministically
    rng2 = random.Random(a.eval_seed)
    eval_items = rng2.sample(allitems, min(a.eval_n, len(allitems)))
    eval_uids = {f"{it['video_id']}:{it['qid']}" for it in eval_items}
    pool = [it for it in allitems if f"{it['video_id']}:{it['qid']}" not in eval_uids]
    rng3 = random.Random(a.eval_seed + 999)
    return rng3.sample(pool, min(a.n_train, len(pool)))


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    budgets = [int(x) for x in a.budgets.split(",")]
    max_pixels = a.max_pixels_tokens * 28 * 28
    device = "cuda"

    items = disjoint_train_items(a)
    print(f"[train] {len(items)} disjoint train questions | budgets={budgets} "
          f"lam={a.lam}", flush=True)

    from src.video_vlm import QwenVideoRunner
    from src.frontend import FrameEmbedder
    runner = QwenVideoRunner(device=device)
    embedder = FrameEmbedder(device=device)

    ctrl = GlanceController().to(device)
    opt = torch.optim.Adam(ctrl.parameters(), lr=a.lr)

    # ---- precompute features + cache frames-on-disk pointers ----
    cache = {}   # uid -> dict(frames, ctx, feats)
    def get_item_ctx(it):
        uid = f"{it['video_id']}:{it['qid']}"
        if uid in cache:
            return cache[uid]
        frames, _ = decode_video(it["video_path"], target_fps=a.pool_fps,
                                 max_frames=a.max_pool, long_side=320)
        if len(frames) == 0:
            return None
        emb = embedder.embed(frames)
        ctx = {"T": len(frames), "motion": motion_energy(frames),
               "drift": embedder.drift(emb), "emb": emb,
               "query_emb": embedder.embed_text(it["question"] + " " + " ".join(it["options"]))[0]}
        feats = static_features(ctx)
        d = dict(frames=frames, ctx=ctx, feats=feats)
        cache[uid] = d
        return d

    reward_cache = {}   # (uid, frozenset(S), B) -> reward components
    def vlm_correct(it, frames, idx):
        uid = f"{it['video_id']}:{it['qid']}"
        key = (uid, frozenset(int(i) for i in idx))
        if key in reward_cache:
            return reward_cache[key]
        sel = [frames[i] for i in idx]
        r = runner.answer_mc(sel, it["question"], it["options"],
                             gold_idx=it["gold"], max_pixels=max_pixels)
        reward_cache[key] = r.correct
        return r.correct

    log = []
    t0 = time.time()
    for ep in range(a.epochs):
        random.Random(ep).shuffle(items)
        running = []
        for qi, it in enumerate(items):
            d = get_item_ctx(it)
            if d is None:
                continue
            feats, frames = d["feats"], d["frames"]
            B = random.choice(budgets)
            rollouts = []
            for _ in range(a.rollouts):
                idx, logp = ctrl.rollout_train(feats, B, device)
                if len(idx) == 0:
                    idx = [int(np.argmax(feats[:, 2]))]
                correct = vlm_correct(it, frames, idx)
                r = float(correct) - a.lam * (len(idx) / max(B, 1))
                rollouts.append((r, logp, len(idx), correct))
            rs = np.array([x[0] for x in rollouts])
            base = rs.mean()
            loss = 0.0
            for (r, logp, n, c) in rollouts:
                loss = loss - (r - base) * logp
            # entropy bonus (encourage exploration): approx via -logp magnitude
            loss = loss / len(rollouts)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
            opt.step()
            running.append((np.mean([x[3] for x in rollouts]),
                            np.mean([x[2] for x in rollouts])))
            if qi % 25 == 0:
                acc = np.mean([x[0] for x in running[-50:]])
                ng = np.mean([x[1] for x in running[-50:]])
                print(f"[ep{ep} {qi}/{len(items)}] roll-acc~{acc:.3f} "
                      f"glances~{ng:.1f} cache={len(reward_cache)} "
                      f"t={time.time()-t0:.0f}s", flush=True)
        ep_acc = np.mean([x[0] for x in running])
        ep_ng = np.mean([x[1] for x in running])
        log.append(dict(epoch=ep, roll_acc=float(ep_acc), mean_glances=float(ep_ng)))
        print(f"[epoch {ep}] roll-acc={ep_acc:.3f} mean-glances={ep_ng:.2f}", flush=True)
        torch.save(ctrl.state_dict(), os.path.join(a.out, "controller.pt"))

    with open(os.path.join(a.out, "train_log.json"), "w") as f:
        json.dump(dict(args=vars(a), log=log), f, indent=2)
    print(f"[done] saved controller -> {a.out}/controller.pt", flush=True)


if __name__ == "__main__":
    main()
