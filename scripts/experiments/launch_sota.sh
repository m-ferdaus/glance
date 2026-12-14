#!/bin/bash
# MATCHED-BUDGET COMPARISON AGAINST THE 2025 SELECTORS.
#
# AKS was already reimplemented and run; this adds the other two training-free
# competitors the related work cites, AdaRD-key (relevance + log-determinant
# diversity with an adaptive fallback) and Q-Frame (query-aware selection with
# multi-resolution allocation, charged on the TOKEN axis so more frames at lower
# resolution is a legal move). Both run on the same pools and the same CLIP
# relevance signal as GLANCE, so only the selection rule differs.
#
# Only the two new policies are run: the question sets are deterministic given
# the seed, so results merge item-matched by video_id:qid with the existing
# uniform / relevance / AKS records. merge overlap is asserted before use.
cd "$(dirname "$0")/../.."   # repository root
mkdir -p logs results
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PY:-python}
POLS=adardkey,qframe

CUDA_VISIBLE_DEVICES=0 $PY eval/run_needle.py --n 150 --seed 0 --distractors 8 \
  --budgets 1,2,4,8,16,32 --policies $POLS \
  --out results/needle_sota > logs/sota_needle.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 $PY eval/run_videoqa.py --dataset nextqa --n 600 --seed 0 \
  --types causal,temporal,descriptive --budgets 1,2,4,8,16 --policies $POLS \
  --out results/nextqa_sota > logs/sota_nextqa.log 2>&1 &

for i in 0 1; do
  g=$((i+2))
  CUDA_VISIBLE_DEVICES=$g $PY eval/run_videoqa.py --dataset videomme --n 1000 --seed 0 \
    --durations medium,long --pool_fps 1.0 --max_pool 180 --seek --shard $i/2 \
    --budgets 1,2,4,8,16,32 --policies $POLS \
    --out results/videomme_sota_s$i > logs/sota_videomme_$i.log 2>&1 &
done
wait

# MLVU and EgoSchema once the long Video-MME shards are done
CUDA_VISIBLE_DEVICES=0 $PY eval/run_videoqa.py --dataset mlvu --n 400 --seed 0 \
  --task_types needle,count,order,anomaly_reco --pool_fps 1.0 --max_pool 180 --seek \
  --shard 0/2 --budgets 1,2,4,8,16,32 --policies $POLS \
  --out results/mlvu_sota_s0 > logs/sota_mlvu_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY eval/run_videoqa.py --dataset mlvu --n 400 --seed 0 \
  --task_types needle,count,order,anomaly_reco --pool_fps 1.0 --max_pool 180 --seek \
  --shard 1/2 --budgets 1,2,4,8,16,32 --policies $POLS \
  --out results/mlvu_sota_s1 > logs/sota_mlvu_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY eval/run_videoqa.py --dataset egoschema --n 500 --seed 0 \
  --budgets 1,2,4,8,16,32 --policies $POLS \
  --out results/egoschema_sota > logs/sota_egoschema.log 2>&1 &
wait
echo "[launch_sota] all SOTA-comparison runs done" >&2
