"""How the SELECTION overhead scales with stream length, and what the active
loop's extra language-model passes actually cost.

The Pareto curves in the paper are denominated in vision tokens sent to the VLM,
which is exactly the term GLANCE reduces and therefore flatters it: GLANCE also
runs CLIP over every candidate frame, and the active variant runs the language
model once per round. Both are measured here, as a function of stream length T.

Run: CUDA_VISIBLE_DEVICES=0 python scripts/measure_scaling.py
"""
import os, sys, time, json, argparse
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from src.video_io import decode_video
from src.frontend import FrameEmbedder
from src.video_vlm import QwenVideoRunner
from src.flops import vision_tflops, llm_tflops
from eval.nextqa import load_nextqa_mc

MP = 144 * 28 * 28


def gt(fn, n=5, warm=2):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(n):
        torch.cuda.synchronize(); t0=time.time(); fn(); torch.cuda.synchronize(); ts.append(time.time()-t0)
    return float(np.median(ts))*1e3


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/decode_cost/scaling.json")
    a = ap.parse_args()
    emb = FrameEmbedder(device="cuda")
    runner = QwenVideoRunner(device="cuda", dtype=torch.float16, attn_implementation="sdpa")
    it = load_nextqa_mc("data/nextqa/MC/test-00000-of-00001.parquet","data/nextqa",n=2,seed=1)[0]
    fr,_ = decode_video(it["video_path"], target_fps=2.0, max_frames=128, long_side=320)

    # (1) front-end cost vs stream length
    fe = {}
    for T in (27, 54, 108, 216, 432, 864, 1728):
        pool = (fr * ((T // len(fr)) + 1))[:T]
        fe[T] = gt(lambda: emb.embed(pool), n=3)
        print(f"  CLIP front-end  T={T:<5} {fe[T]:8.1f} ms   ({fe[T]/T:.2f} ms/frame)", flush=True)

    # (2) VLM cost vs budget (independent of T)
    vlm = {}
    for K in (1,2,4,8,16,32):
        sel = [fr[i] for i in np.linspace(0,len(fr)-1,min(K,len(fr))).round().astype(int)]
        vlm[K] = gt(lambda: runner.answer_mc(sel, it["question"], it["options"], max_pixels=MP), n=3)
    print("  VLM ms by K:", {k: round(v) for k,v in vlm.items()}, flush=True)

    # (3) the active loop's extra language-model passes, from the real rollouts
    tr = [json.loads(l) for l in open("results/active_nextqa/traces.jsonl")]
    act = {}
    for tau in (0.1,0.3,0.5,0.7,0.9,0.99):
        rounds, vtok_final, lm_tf, one_tf = [], [], [], []
        for t in tr:
            st = t["active"]
            if not st: continue
            stop_i = next((i for i,s in enumerate(st) if s["margin"]>=tau), len(st)-1)
            steps = st[:stop_i+1]
            rounds.append(len(steps))
            vtok_final.append(steps[-1]["vtok"])
            # vision encoder caches -> pay vision once for the final set; the LM
            # runs once per round on the sequence available at that round
            lm_tf.append(sum(llm_tflops(s["vtok"]+40, s["vtok"]) for s in steps))
            one_tf.append(llm_tflops(steps[-1]["vtok"]+40, steps[-1]["vtok"]))
        act[tau] = dict(mean_rounds=float(np.mean(rounds)),
                        mean_vtok=float(np.mean(vtok_final)),
                        lm_tflops_total=float(np.mean(lm_tf)),
                        lm_tflops_singlepass=float(np.mean(one_tf)),
                        vision_tflops=float(np.mean([vision_tflops(v) for v in vtok_final])))
        r=act[tau]
        print(f"  active tau={tau:<5} rounds {r['mean_rounds']:.2f}  vision {r['vision_tflops']:5.2f} TF  "
              f"LM {r['lm_tflops_total']:5.2f} TF (single pass {r['lm_tflops_singlepass']:.2f})  "
              f"LM overhead x{r['lm_tflops_total']/max(r['lm_tflops_singlepass'],1e-9):.2f}", flush=True)

    json.dump({"frontend_ms_by_T": fe, "vlm_ms_by_K": vlm, "active": act},
              open(a.out,"w"), indent=2)
    print("->", a.out)


if __name__ == "__main__":
    main()
