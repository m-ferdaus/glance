#!/usr/bin/env bash
# Revision experiments (reviewer comments 1-3), one chain per A100.
#   GPU0  needle protocol + random baselines (x3 draws) + causal glancing
#   GPU1  NExT-QA + EgoSchema random baselines
#   GPU2  Video-MME + MLVU random baselines + causal glancing
#   GPU3  pool-size (decode-budget) ablation on the needle
set -u
cd "$(dirname "$0")/../.."   # repository root
mkdir -p logs results
PY=${PY:-python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p logs

RAND=uniform,random0,random1,random2

gpu0() {
  CUDA_VISIBLE_DEVICES=0 $PY eval/run_needle.py --n 150 --seed 0 --distractors 8 \
    --budgets 1,2,4,8,16,32 \
    --policies "$RAND,relevance,relevance_causal" \
    --out results/needle_rand > logs/needle_rand.log 2>&1
}

gpu1() {
  CUDA_VISIBLE_DEVICES=1 $PY eval/run_videoqa.py --dataset nextqa --n 600 --seed 0 \
    --budgets 1,2,4,8,16 --policies "$RAND,relevance_causal" \
    --out results/nextqa_rand > logs/nextqa_rand.log 2>&1
  CUDA_VISIBLE_DEVICES=1 $PY eval/run_videoqa.py --dataset egoschema --n 200 --seed 0 \
    --pool_fps 1.0 --max_pool 180 --budgets 1,2,4,8,16,32 --policies "$RAND" \
    --out results/egoschema_rand > logs/egoschema_rand.log 2>&1
}

gpu2() {
  CUDA_VISIBLE_DEVICES=2 $PY eval/run_videoqa.py --dataset videomme --seek --n 1000 --seed 0 \
    --durations medium,long --groups localizable,holistic \
    --pool_fps 1.0 --max_pool 180 --budgets 1,2,4,8,16,32 \
    --policies "$RAND,relevance_causal" \
    --out results/videomme_rand > logs/videomme_rand.log 2>&1
  CUDA_VISIBLE_DEVICES=2 $PY eval/run_videoqa.py --dataset mlvu --seek --n 200 --seed 0 \
    --task_types needle --pool_fps 1.0 --max_pool 180 --budgets 1,2,4,8,16,32 \
    --policies "$RAND,relevance,relevance_causal" \
    --out results/mlvu_rand > logs/mlvu_rand.log 2>&1
}

# decode-budget ablation: shrink the candidate pool (fewer frames decoded per
# clip) and see what the selection policy loses. This is the knob that trades
# decode cost against selection quality, so it is what makes the decode term in
# the cost model actionable.
gpu3() {
  for FPC in 3 6 12; do
    CUDA_VISIBLE_DEVICES=3 $PY eval/run_needle.py --n 150 --seed 0 --distractors 8 \
      --frames_per_clip $FPC --budgets 1,2,4,8,16,32 \
      --policies uniform,relevance \
      --out results/needle_pool$FPC > logs/needle_pool$FPC.log 2>&1
  done
}

gpu0 & gpu1 & gpu2 & gpu3 &
wait
echo "[all done]"
