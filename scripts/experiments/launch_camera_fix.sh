#!/bin/bash
# CAMERA-READY, lane 2 relaunched with a POOL FIX.
#
# Auditing the item matching for the camera-ready found that on EgoSchema the
# uniform / random / GLANCE runs used the 1 fps, 180-frame pool (run_revision.sh)
# while the AKS family (egoschema_aksfull_s*) and AdaRD-key / Q-Frame
# (egoschema_sota, launch_sota.sh) were launched without --pool_fps/--max_pool and
# so ran on run_videoqa.py's default 2 fps, 128-frame pool. Table 1's EgoSchema
# column therefore compared selectors on DIFFERENT candidate pools, which is
# exactly what the protocol promises not to do. Every pool-ranking policy is
# re-run here on the canonical pool, the same 200 questions, so the column is
# item- AND pool-matched. The old 128-frame runs are kept on disk, not used.
cd "$(dirname "$0")/../.."   # repository root
mkdir -p logs results
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PY:-python}
B="--budgets 1,2,4,8,16,32"
EGO_POL=bolt25,bolt30,adardkey,qframe,aks00,aks04,aks08,aks12,aks16,aks20,aks24,aks28,aks32
EGO="--dataset egoschema --n 200 --seed 0 --pool_fps 1.0 --max_pool 180 $B --policies $EGO_POL"

lane2() {   # GPU 0
  CUDA_VISIBLE_DEVICES=0 $PY eval/run_videoqa.py --dataset nextqa --n 600 --seed 0 \
    --types causal,temporal,descriptive --budgets 1,2,4,8,16 --policies bolt25,bolt30 \
    --out results/nextqa_bolt > logs/camera_nextqa_bolt.log 2>&1
  CUDA_VISIBLE_DEVICES=0 $PY eval/run_videoqa.py $EGO --shard 0/2 \
    --out results/egoschema_pool180_s0 > logs/camera_ego180_0.log 2>&1
  CUDA_VISIBLE_DEVICES=0 $PY eval/run_needle.py --n 150 --distractors 8 $B --seed 0 \
    --distractor_mode similar --policies adardkey,qframe,bolt25 \
    --out results/needle_similar_sota > logs/camera_similar.log 2>&1
}
lane5() {   # GPU 0
  CUDA_VISIBLE_DEVICES=0 $PY eval/run_videoqa.py $EGO --shard 1/2 \
    --out results/egoschema_pool180_s1 > logs/camera_ego180_1.log 2>&1
}
lane2 & lane5 &
wait
echo "[launch_camera_fix] done $(date)" > logs/camera_fix_DONE
