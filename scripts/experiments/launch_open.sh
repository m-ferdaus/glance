#!/bin/bash
# OPEN-ENDED TRANSFER runs. Evaluates free-form generation (no options, so no
# option text for either the VLM or the relevance signal to exploit) on the same
# question sets as the MC results: MLVU localizable, where the MC pooled gain is
# +5.3 points and survives FDR, and NExT-QA, where the MC pooled test is null.
#
# GPU0 already carries MLVU shard 0, started by hand the moment it came free.
# This queue places the remaining three shards once the sensitivity sweeps
# release their GPUs. The gate is the absence of run_needle processes, not a
# "[done]" line: the resolution sweep runs three jobs sequentially on one GPU
# and writes "[done]" after each.
cd "$(dirname "$0")/../.."   # repository root
mkdir -p logs results
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PY:-python}
POLS=uniform,uniform_mid,relevance,relevance_div

while pgrep -f "run_need[l]e\.py" > /dev/null; do sleep 60; done
echo "[launch_open] sensitivity sweeps finished, starting remaining shards" >&2

CUDA_VISIBLE_DEVICES=1 $PY eval/run_open.py --dataset mlvu \
  --task_types needle,count,order,anomaly_reco --n 400 --shard 1/2 \
  --policies $POLS --query_mode both --pool_fps 1.0 --max_pool 180 --seek \
  --out results/open_mlvu_s1 > logs/open_mlvu_1.log 2>&1 &

for i in 0 1; do
  g=$((i+2))
  CUDA_VISIBLE_DEVICES=$g $PY eval/run_open.py --dataset nextqa \
    --types causal,temporal,descriptive --n 600 --shard $i/2 \
    --policies $POLS --query_mode both --pool_fps 2.0 --max_pool 128 \
    --out results/open_nextqa_s$i > logs/open_nextqa_$i.log 2>&1 &
done
wait
echo "[launch_open] all open-ended runs done" >&2
