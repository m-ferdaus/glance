#!/bin/bash
# Core runs whose commands were typed at the shell and never saved in a launch
# script: the uniform-midpoint grid, AKS threshold sweeps, smoothed relevance,
# the hard-distractor needle variants, and the GLANCE / grid runs on NExT-QA,
# Video-MME, MLVU and EgoSchema.
#
# The commands below were RECONSTRUCTED from the run logs (question counts,
# shard sizes, policy lists, budgets) and the per-benchmark protocol settings in
# Supp. Sec. S2. The shipped records in results/ agree with them on policy list,
# budgets and candidate-pool size for every directory, and for the 20 NExT-QA,
# Video-MME, MLVU and EgoSchema directories the dataset loaders, called with these
# arguments, select exactly the questions in the records. The other launch scripts
# in this folder are the scripts as they were run.
#
# Runs are sequential on one GPU. Pick a subset with ONLY, e.g.
#   ONLY="needle_unimid egoschema_full" bash scripts/experiments/run_core.sh
# A directory that already holds a records.jsonl is skipped.
cd "$(dirname "$0")/../.."   # repository root
mkdir -p logs results
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PY=${PY:-python}

B6="--budgets 1,2,4,8,16,32"
NEEDLE="eval/run_needle.py --n 150 --seed 0 --distractors 8 $B6"
NEXTQA="eval/run_videoqa.py --dataset nextqa --n 600 --seed 0 --budgets 1,2,4,8,16"
VMME="eval/run_videoqa.py --dataset videomme --n 1000 --seed 0 --durations medium,long --pool_fps 1.0 --max_pool 180 --seek $B6"
MLVU="eval/run_videoqa.py --dataset mlvu --n 400 --seed 0 --task_types needle,count,order,anomaly_reco --pool_fps 1.0 --max_pool 180 --seek $B6"
EGO="eval/run_videoqa.py --dataset egoschema --n 200 --seed 0 --pool_fps 1.0 --max_pool 180 $B6"
LOC=uniform,uniform_mid,random0,relevance,relevance_sm,aks00,aks28
AKS9=aks00,aks04,aks08,aks12,aks16,aks20,aks24,aks28,aks32

run() {   # run <out-dir> <args...>
  local out=$1; shift
  if [ -n "${ONLY:-}" ] && ! [[ " $ONLY " == *" $out "* ]]; then return; fi
  if [ -s "results/$out/records.jsonl" ]; then echo "[skip] $out exists"; return; fi
  echo "[run] $out  $(date +%H:%M)"
  $PY "$@" --out "results/$out" > "logs/$out.log" 2>&1 || echo "[FAIL] $out (see logs/$out.log)"
}

# ---- needle-in-a-haystack (NExT-QA clips, 9 x 24-frame pool) ----------------
run needle_unimid   $NEEDLE --policies uniform_mid
run needle_aks      $NEEDLE --policies aks00,aks04,aks08,aks12,aks16
run needle_aks2     $NEEDLE --policies aks20,aks24,aks28,aks32
run needle_sm       $NEEDLE --policies relevance_sm,relevance_sm_div
# hard distractors need the per-video CLIP embeddings in results/video_emb
# (shipped; rebuild with: python eval/cache_video_emb.py --shard i/4, i = 0..3)
run needle_similar  $NEEDLE --distractor_mode similar --policies $LOC
run needle_hardq    $NEEDLE --distractor_mode hardq   --policies $LOC

# ---- NExT-QA (2 fps, 128-frame pool) -----------------------------------------
run nextqa_main     $NEXTQA --policies uniform,motion,diversity,hybrid,relevance,relevance_div
run nextqa_unimid   $NEXTQA --policies uniform_mid
run nextqa_aks      $NEXTQA --policies aks00,aks04,aks08,aks12,aks16
run nextqa_sm       $NEXTQA --policies relevance_sm,relevance_sm_div

# ---- Video-MME medium + long (1 fps, 180-frame pool, seek decoding) ----------
for i in 0 1 2; do run videomme_rel_s$i    $VMME --shard $i/3 --policies relevance,relevance_div; done
for i in 0 1; do
  run videomme_unimid_s$i $VMME --shard $i/2 --policies uniform_mid
  run videomme_aks_s$i    $VMME --shard $i/2 --policies aks00,aks28,aks32
  run videomme_sm_s$i     $VMME --shard $i/2 --policies relevance_sm,relevance_sm_div
done

# ---- MLVU localizable tasks (1 fps, 180-frame pool) --------------------------
for i in 0 1; do
  run mlvu_loc_s$i     $MLVU --shard $i/2 --policies $LOC
  run mlvu_aksfull_s$i $MLVU --shard $i/2 --policies $AKS9
done

# ---- EgoSchema subset (1 fps, 180-frame pool) --------------------------------
run egoschema_full    $EGO --policies uniform,random0,random1,random2,relevance,relevance_div,relevance_causal
run egoschema_unimid  $EGO --policies uniform_mid
run egoschema_sm      $EGO --policies relevance_sm,relevance_sm_div

echo "[run_core] done $(date)"
