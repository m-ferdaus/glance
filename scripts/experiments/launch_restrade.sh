#!/bin/bash
# THE COUNT/RESOLUTION TRADE, SWEPT.
#
# Diagnosis first: on the needle protocol our loss to AKS and Q-Frame is entirely
# a needle-recall loss, and it has two causes, both accounting rather than
# algorithmic. (a) Our temporal gap pushes frames off a contiguous target: at K=2
# it spaces them 94 apart against AKS's 29, and recall drops from .048 to .031.
# (b) Q-Frame encodes 1.25x more frames for the same tokens and doubles recall at
# K=1. Neither is a smarter ranking rule.
#
# So sweep the axis nobody swept: given a budget of K frames' worth of TOKENS,
# encode n = K/tier frames at tier x the baseline resolution. Selection is plain
# top-n relevance with no gap. The uniform-grid arm is the control that decides
# whether any gain belongs to the trade or to the selection.
#
# Tuned on a DEV half and reported on TEST, per this paper's own held-out rule.
cd "$(dirname "$0")/../.."   # repository root
mkdir -p logs results
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PY:-python}
COMMON="--n 150 --seed 0 --distractors 8 --budgets 1,2,4,8,16,32"

CUDA_VISIBLE_DEVICES=0 $PY eval/run_needle.py $COMMON \
  --policies res2000,res1000,res0500 --out results/needle_res_a > logs/restrade_a.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY eval/run_needle.py $COMMON \
  --policies res0250,res0125 --out results/needle_res_b > logs/restrade_b.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY eval/run_needle.py $COMMON \
  --policies ures0500,ures0250 --out results/needle_res_c > logs/restrade_c.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $PY eval/run_needle.py $COMMON \
  --policies ures1000,ures0125 --out results/needle_res_d > logs/restrade_d.log 2>&1 &
wait
echo "[restrade] needle sweep done" >&2
