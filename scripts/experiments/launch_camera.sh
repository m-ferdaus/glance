#!/bin/bash
# CAMERA-READY RUNS (round-2 reviews, Oct 2026).
#
#  1. BOLT (Liu et al., CVPR 2025) inverse transform sampling, reviewer hNgs: the
#     closest prior audit, whose selector was cited but not run. Same pools, same
#     CLIP relevance, same item sets as launch_sota.sh, at BOTH published powers
#     (2.5: NExT-QA/EgoSchema, 3: Video-MME/MLVU) so the per-dataset default is the
#     headline and the other is a sensitivity check.
#  2. Needle draw 2 (seed 1) for BOLT, so it joins the re-draw table.
#  3. Distractor hardness for AdaRD-key, Q-Frame and BOLT. The paper said every
#     selector falls below chance under question-hard clutter, but those runs had
#     only GLANCE and AKS. Running the rest makes the claim measured, or corrects it.
#
# Two lanes per free A100 (GPUs 2-3 belong to another project). Records merge
# item-matched by video_id:qid with the existing runs, as for launch_sota.sh.
cd "$(dirname "$0")/../.."   # repository root
mkdir -p logs results
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PY:-python}
B="--budgets 1,2,4,8,16,32"
BP=bolt25,bolt30
ND="--n 150 --distractors 8 $B"

lane1() {   # GPU 0
  CUDA_VISIBLE_DEVICES=0 $PY eval/run_needle.py $ND --seed 0 --policies $BP \
    --out results/needle_bolt > logs/camera_needle_bolt.log 2>&1
  CUDA_VISIBLE_DEVICES=0 $PY eval/run_needle.py $ND --seed 1 --policies $BP \
    --out results/fresh_bolt > logs/camera_fresh_bolt.log 2>&1
  CUDA_VISIBLE_DEVICES=0 $PY eval/run_needle.py $ND --seed 0 --distractor_mode hardq \
    --policies adardkey,qframe,bolt25 --out results/needle_hardq_sota > logs/camera_hardq.log 2>&1
}
lane2() {   # GPU 0
  CUDA_VISIBLE_DEVICES=0 $PY eval/run_videoqa.py --dataset nextqa --n 600 --seed 0 \
    --types causal,temporal,descriptive --budgets 1,2,4,8,16 --policies $BP \
    --out results/nextqa_bolt > logs/camera_nextqa_bolt.log 2>&1
  CUDA_VISIBLE_DEVICES=0 $PY eval/run_videoqa.py --dataset egoschema --n 500 --seed 0 \
    $B --policies $BP --out results/egoschema_bolt > logs/camera_egoschema_bolt.log 2>&1
  CUDA_VISIBLE_DEVICES=0 $PY eval/run_needle.py $ND --seed 0 --distractor_mode similar \
    --policies adardkey,qframe,bolt25 --out results/needle_similar_sota > logs/camera_similar.log 2>&1
}
lane_vm() { # GPU 1, shard $1 of 2
  i=$1
  CUDA_VISIBLE_DEVICES=1 $PY eval/run_videoqa.py --dataset videomme --n 1000 --seed 0 \
    --durations medium,long --pool_fps 1.0 --max_pool 180 --seek --shard $i/2 \
    $B --policies $BP --out results/videomme_bolt_s$i > logs/camera_videomme_bolt_$i.log 2>&1
  CUDA_VISIBLE_DEVICES=1 $PY eval/run_videoqa.py --dataset mlvu --n 400 --seed 0 \
    --task_types needle,count,order,anomaly_reco --pool_fps 1.0 --max_pool 180 --seek \
    --shard $i/2 $B --policies $BP --out results/mlvu_bolt_s$i > logs/camera_mlvu_bolt_$i.log 2>&1
}

lane1 & lane2 & lane_vm 0 & lane_vm 1 &
wait
echo "[launch_camera] all camera-ready runs done $(date)" > logs/camera_DONE
