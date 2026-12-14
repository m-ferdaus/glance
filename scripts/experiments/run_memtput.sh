#!/bin/bash
# Peak memory and throughput are latency-sensitive, and RESULTS.md already notes
# that decode timings move with host load, so this waits for a fully idle machine
# rather than contending with the benchmark runs.
cd "$(dirname "$0")/../.."   # repository root
mkdir -p logs results
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
while pgrep -f "run_video[q]a.py|run_need[l]e.py" > /dev/null; do sleep 60; done
sleep 30
CUDA_VISIBLE_DEVICES=0 ${PY:-python} \
  scripts/measure_memory_throughput.py --n 12 --warm 3 \
  --out results/mem_tput > logs/mem_tput.log 2>&1
echo "[memtput] done" >&2
