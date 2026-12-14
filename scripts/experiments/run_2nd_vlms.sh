#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.."   # repository root
mkdir -p logs results
PY=${PY:-python}
export CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
declare -A M=( [needle_qwen25]="Qwen/Qwen2.5-VL-7B-Instruct" [needle_llavaov]="llava-hf/llava-onevision-qwen2-7b-ov-hf" )
for out in needle_qwen25 needle_llavaov; do
  echo "[2ndvlm] $out = ${M[$out]} $(date)"
  $PY eval/run_needle.py --n 150 --seed 0 --distractors 8 --budgets 1,2,4,8,16,32 \
    --policies uniform,motion,diversity,relevance,relevance_div \
    --model_id "${M[$out]}" --out results/$out > logs/$out.log 2>&1
  echo "[2ndvlm] $out DONE $(date)"
done
touch results/.vlms_complete
echo "[2ndvlm] ALL DONE $(date)"
