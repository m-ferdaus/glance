#!/bin/bash
# Round-2 allocation-shape search, five configurations fixed in PREREGISTER_restrade.md.
# Chosen on the DEV half, reported on TEST. No further variants will be run against
# this test half.
cd "$(dirname "$0")/../.."   # repository root
mkdir -p logs results
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PY:-python}
C="--n 150 --seed 0 --distractors 8 --budgets 1,2,4,8,16,32"
CUDA_VISIBLE_DEVICES=0 $PY eval/run_needle.py $C --policies mixA,mixB --out results/needle_mix_a > logs/mix_a.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY eval/run_needle.py $C --policies mixC,mixD --out results/needle_mix_b > logs/mix_b.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY eval/run_needle.py $C --policies mixE      --out results/needle_mix_c > logs/mix_c.log 2>&1 &
wait
echo "[mixres] done" >&2
