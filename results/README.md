# Per-question results

Each `<run>/records.jsonl` has one JSON object per (question, policy, budget). These
are the files `eval/camera_stats.py` and `eval/camera_tables.py` read; together with
`e2e_timing/e2e.json` they are the only inputs of the generated tables. The command that produced each
directory is listed in [../scripts/experiments/README.md](../scripts/experiments/README.md).

| Field | Meaning |
|---|---|
| `video_id`, `qid` | question identity; `video_id:qid` is the key for item matching across runs |
| `qtype`, `group` | benchmark question type and its group (e.g. `localizable` / `holistic`) |
| `gold`, `pred`, `correct` | gold option index (benchmark runs), predicted letter, and whether it is right |
| `policy`, `budget` | selection rule and frame budget K |
| `pool_T` | candidate-pool size the rule chose from |
| `sel_idx` | the selected pool indices, in temporal order |
| `n_frames`, `vision_tokens` | frames and vision tokens actually encoded |
| `peakedness` | how concentrated the question's relevance curve is over the pool (benchmark runs) |
| `needle_*` | needle protocol only: needle fraction, hits, recall and precision of the selection |

`eff_vmme_full/records.jsonl` (selection vs. FastV) uses its own fields: `method`, `K`,
`keep_ratio`, `prune_layer`, `vis_tokens`, `seq_full`, `correct`.

The other files:

- `e2e_timing/e2e.json`: direct end-to-end timing per question and budget, with GPU,
  library versions and host load (Fig. 2, Table 1, Supp. Table S30)
- `decode_cost/decode_cost.json`: per-component decode, front-end and VLM cost (the
  component-sum fallback of `make_camera_figs.py` when direct timing is absent)
- `active_nextqa/traces.jsonl`: closed-loop glancing rollouts (Supp. Fig. S3)
- `video_emb/shard*.npz`: mean CLIP embedding per NExT-QA video, used to pick
  look-alike and question-hard distractors
- `camera_stats.json`, `camera_redraw.json`, `restrade.json`, `mixres.json`,
  `sched.json`: the statistics as shipped with the camera-ready paper; `bash
  scripts/reproduce_tables.sh` rewrites them (identically up to floating-point rounding)
