# Which command produced which results directory

The launch scripts in this folder are the ones that were run for the paper. Two lines
were changed in each. The repository root is now found from the script's own location,
and the interpreter is `${PY:-python}`. Each script states its GPU assignment (four
A100s), so edit `CUDA_VISIBLE_DEVICES` to match your machine. Every script runs from
any directory and writes to `results/` and `logs/` at the repository root.

`run_core.sh` covers the runs whose commands were typed at the shell and never saved.
It was reconstructed from the run logs. For every directory it lists, the shipped
records match it on policy list, budgets and candidate-pool size. For the 20
benchmark directories (all but the needle ones), the dataset loaders called with its
arguments select exactly the questions in the records.
Unlike the historical scripts, it runs sequentially on one GPU, skips finished
directories, and takes `ONLY="dir1 dir2"` to run a subset.

Runs merge by question id (`video_id:qid`). Directories that add policies to the same
benchmark are therefore combined item-matched by `eval/camera_stats.py`. A
benchmark's question set is fixed by `--n` and `--seed`, and shards by `--shard i/N`.

| results/ directory | Script | Policies |
|---|---|---|
| `needle_rand` | `run_revision.sh` | uniform, random0-2, relevance, relevance_causal |
| `needle_unimid`, `needle_aks`, `needle_aks2`, `needle_sm` | `run_core.sh` | uniform_mid; AKS thresholds; smoothed relevance |
| `needle_similar`, `needle_hardq` | `run_core.sh` | hard-distractor needle (`--distractor_mode`) |
| `needle_sota` | `launch_sota.sh` | adardkey, qframe |
| `needle_bolt`, `needle_hardq_sota` | `launch_camera.sh` | bolt25/30; published rules under question-hard distractors |
| `needle_similar_sota` | `launch_camera_fix.sh` | published rules under look-alike distractors |
| `fresh_base`, `fresh_aks_a`, `fresh_aks_b`, `fresh_sched_a`, `fresh_sched_b` | `launch_sched.sh` | second needle draw (`--seed 1`), pre-registered round 3 |
| `fresh_bolt` | `launch_camera.sh` | BOLT on the second draw |
| `needle_res_a`-`d` | `launch_restrade.sh` | pre-registered round 1 (count/resolution trade) |
| `needle_mix_a`-`c` | `launch_mixres.sh` | pre-registered round 2 (allocation shapes) |
| `nextqa_main`, `nextqa_unimid`, `nextqa_aks`, `nextqa_sm` | `run_core.sh` | grids, GLANCE, AKS, smoothed relevance |
| `nextqa_rand` | `run_revision.sh` | uniform, random0-2, relevance_causal |
| `nextqa_sota` | `launch_sota.sh` | adardkey, qframe |
| `nextqa_bolt` | `launch_camera_fix.sh` | bolt25, bolt30 |
| `videomme_rand` | `run_revision.sh` | uniform, random0-2, relevance_causal |
| `videomme_rel_s0`-`s2`, `videomme_unimid_s*`, `videomme_aks_s*`, `videomme_sm_s*` | `run_core.sh` | GLANCE, midpoint grid, AKS, smoothed relevance |
| `videomme_sota_s*` | `launch_sota.sh` | adardkey, qframe |
| `videomme_bolt_s*` | `launch_camera.sh` | bolt25, bolt30 |
| `mlvu_loc_s*`, `mlvu_aksfull_s*` | `run_core.sh` | grids, random, GLANCE, AKS sweep |
| `mlvu_sota_s*` | `launch_sota.sh` | adardkey, qframe |
| `mlvu_bolt_s*` | `launch_camera.sh` | bolt25, bolt30 |
| `egoschema_full`, `egoschema_unimid`, `egoschema_sm` | `run_core.sh` | grids, random, GLANCE variants |
| `egoschema_pool180_s0`, `_s1` | `launch_camera_fix.sh` | every published rule on the 1 fps / 180-frame pool |
| `active_nextqa` | `python eval/run_active.py --dataset nextqa --n 300 --out results/active_nextqa` | closed-loop glancing traces |
| `eff_vmme_full` | `python eval/run_efficiency.py --dataset videomme --n 400 --budgets 4,8,16,32 --keep_ratios 0.1,0.25,0.5,0.75 --prune_layer 3 --out results/eff_vmme_full` | selection vs. FastV |
| `e2e_timing` | `python scripts/measure_e2e.py --out results/e2e_timing` | direct end-to-end timing |
| `decode_cost` | `python scripts/measure_decode.py --vlm --out results/decode_cost` | per-component cost |
| `video_emb` | `python eval/cache_video_emb.py --shard i/4` (i = 0..3) | per-video CLIP embeddings for hard distractors |

Two outputs of these scripts are not read by the paper, and are not shipped:

- `egoschema_sota` (`launch_sota.sh`) and `egoschema_bolt` (`launch_camera.sh`) ran on
  the runner's default 2 fps / 128-frame pool. GLANCE and the grids used the
  1 fps / 180-frame pool, so every published rule was rerun on that pool
  (`egoschema_pool180_s*`), and only those reruns enter the tables.
- `launch_open.sh`, `run_2nd_vlms.sh` and `run_memtput.sh` produce the open-ended,
  model-family and memory/throughput runs of the supplement. Their tables are typeset
  directly in the supplement, and their records are not part of this release.
