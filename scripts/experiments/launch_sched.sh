#!/bin/bash
# Round 3 on a FRESH needle draw (seed 1). The seed-0 split was used by rounds 1
# and 2 and is not reused: PREREGISTER_restrade.md closed that test half.
# Every policy is re-run on the new draw so the comparison is item-matched there.
cd "$(dirname "$0")/../.."   # repository root
mkdir -p logs results
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PY:-python}
C="--n 150 --seed 1 --distractors 8 --budgets 1,2,4,8,16,32"

CUDA_VISIBLE_DEVICES=1 $PY eval/run_needle.py $C \
  --policies schedS1,schedS2 --out results/fresh_sched_a > logs/sched_a.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY eval/run_needle.py $C \
  --policies schedS3,schedS4 --out results/fresh_sched_b > logs/sched_b.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $PY eval/run_needle.py $C \
  --policies uniform,uniform_mid,relevance,qframe --out results/fresh_base > logs/sched_c.log 2>&1 &
wait
# AKS at its best threshold needs the whole family on the fresh draw too
CUDA_VISIBLE_DEVICES=1 $PY eval/run_needle.py $C \
  --policies aks00,aks08,aks16 --out results/fresh_aks_a > logs/sched_d.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY eval/run_needle.py $C \
  --policies aks24,aks32,adardkey --out results/fresh_aks_b > logs/sched_e.log 2>&1 &
wait
echo "[sched] fresh needle round done" >&2
