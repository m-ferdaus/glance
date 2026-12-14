"""Per-signal cost of the cheap front-end.

Sec. 4 lists three signals (motion energy, CLIP relevance, appearance drift) but
GLANCE itself consumes only the relevance term; motion feeds the motion baseline
and drift only the learned controller of the supplement. This times each signal
separately so the paper can attribute cost to the policy that actually uses it.

Run: CUDA_VISIBLE_DEVICES=0 python scripts/measure_frontend.py
"""
import os, sys, time, json, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from src.video_io import decode_video, motion_energy
from src.frontend import FrameEmbedder
from eval.nextqa import load_nextqa_mc


def gt(fn, n=7, warm=2, cuda=False):
    for _ in range(warm): fn()
    if cuda: torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        if cuda: torch.cuda.synchronize()
        t0 = time.time(); fn()
        if cuda: torch.cuda.synchronize()
        ts.append(time.time() - t0)
    return float(np.median(ts)) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/decode_cost/frontend.json")
    a = ap.parse_args()
    emb = FrameEmbedder(device="cuda")
    items = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet", "data/nextqa", n=4, seed=1)
    fr, _ = decode_video(items[0]["video_path"], target_fps=2.0, max_frames=128, long_side=320)
    q = items[0]["question"]

    res = {}
    for T in (27, 54, 108, 216):
        pool = (fr * ((T // len(fr)) + 1))[:T]
        e = emb.embed(pool)
        res[str(T)] = {
            "motion_ms":    gt(lambda: motion_energy(pool), n=5),
            "clip_img_ms":  gt(lambda: emb.embed(pool), n=5, cuda=True),
            "clip_text_ms": gt(lambda: emb.embed_text(q), n=9, cuda=True),
            "drift_ms":     gt(lambda: FrameEmbedder.drift(e), n=9),
        }
        r = res[str(T)]
        r["relevance_only_ms"] = r["clip_img_ms"] + r["clip_text_ms"]
        r["all_three_ms"] = r["relevance_only_ms"] + r["motion_ms"] + r["drift_ms"]
        print(f"T={T:<4} motion {r['motion_ms']:7.1f} | CLIP-img {r['clip_img_ms']:7.1f} | "
              f"CLIP-txt {r['clip_text_ms']:5.1f} | drift {r['drift_ms']:6.2f} | "
              f"relevance-only {r['relevance_only_ms']:7.1f} | all {r['all_three_ms']:7.1f} ms", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print("->", a.out)


if __name__ == "__main__":
    main()
