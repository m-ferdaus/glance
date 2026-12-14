# Frames Are Not Free: Auditing the Cost of Question-Conditioned Frame Selection for Video VLMs

**Md Meftahul Ferdaus, Md Rasel Sarkar, Tanmoy Dam, Sreenatha Anavatti**

IEEE/CVF Winter Conference on Applications of Computer Vision (**WACV 2027**)

[Paper (camera-ready)](paper/Frames_Are_Not_Free_WACV2027_camera.pdf) ·
[Supplementary material](paper/Frames_Are_Not_Free_WACV2027_supplementary.pdf) ·
[Citation](#citation)

This repository has the code, the per-question results and the analysis scripts behind
every table and data figure in the paper. The tables and figures can be rebuilt on a CPU in about 30 seconds.

## Overview

Video vision-language models usually encode a uniform grid of frames. Several
training-free selectors published in 2025 instead pick the frames that match the
question, and report large savings. Each counts its savings in vision tokens or FLOPs
and uses its own relevance scorer, so their results cannot be compared directly. This
paper audits the **selection rules** (not the full systems) under one protocol. Four
published rules (AKS, AdaRD-key, Q-Frame, BOLT) and a simple rule of ours (GLANCE)
share the same candidate pools and the same CLIP relevance score. The whole pipeline,
from video decoding to the answer, is timed.

Main findings (numbers from the camera-ready paper; all of them regenerate from this repository):

- **No winner among the rules.** No difference between GLANCE and a published rule
  survives Benjamini-Hochberg correction (0 of 24 tested cells). Still, 4 of 30
  confidence intervals exclude zero, and 3 of those 4 favor a competitor. On natural long
  video, all rules are statistically equivalent within +/-3.4 accuracy points (TOST).
- **Selection does help where the answer is local.** When the answer sits in a short
  segment, every rule scores above a tuned uniform grid.
- **Four reporting choices decide how large the gain looks.**
  1. *Cost axis.* Vision-token counts hide the cost of decoding every candidate frame.
     Timed end to end, every selector is 4.4x slower than the grid.
  2. *Chance line.* A uniform grid finds the answer segment at the chance rate, so
     recall gains over the grid are gains over chance.
  3. *Multiple testing.* Per-budget significance tests do not survive correction.
  4. *Answer format.* Multiple choice lets a model answer without seeing the evidence.
- **Failure case.** Distractors that resemble the question push every selector's recall
  below chance (0.53x to 0.84x).

The repository also contains the **streaming needle-in-a-haystack protocol**. It
hides one answer-bearing NExT-QA clip among 8 distractor clips and records accuracy
together with needle-recall. It is built on the fly from public data, so nothing
extra is downloaded.

## Repository layout

```
src/        selection rules, decoding, CLIP front-end, VLM runners
  policies.py          every selection rule: uniform grids, random, GLANCE variants,
                       AKS, AdaRD-key, Q-Frame, BOLT (+ the pre-registered variants)
  video_io.py          OpenCV decoding (sequential and seek), motion / color signals
  frontend.py          frozen CLIP / SigLIP front-end: frame and question embeddings
  video_vlm.py         Qwen2-VL / Qwen2.5-VL multiple-choice scoring, exact token cost,
                       multi-resolution input for Q-Frame
  llava_ov_runner.py, llava15_runner.py   other answering VLMs (Supp., model families)
  fastv.py, flops.py   FastV token pruning and the FLOPs model (efficiency baseline)
  glance_controller.py, trained_selector.py   learned variants (Supp., closed loop)
eval/       dataset loaders, experiment runners, statistics
  run_videoqa.py       NExT-QA, Video-MME, MLVU, EgoSchema at any policies x budgets
  run_needle.py        the needle-in-a-haystack protocol (random / similar / hardq distractors)
  run_open.py          open-ended (option-free) scoring
  run_active*.py, run_efficiency.py   closed-loop glancing and the FastV comparison
  camera_stats.py      every statistic in the paper (permutation tests, bootstrap, BH, TOST)
  camera_tables.py     every camera-ready table + the macro file with each quoted number
  restrade_analysis.py, mixres_analysis.py, sched_analysis.py   pre-registered rounds
scripts/    entry points
  check_policies.py    CPU check of all selection rules (seconds, no model)
  smoke_test.py        GPU check: decode -> CLIP -> select -> Qwen2-VL on 4 questions
  reproduce_tables.sh  rebuild all tables, statistics and data figures from results/
  make_*fig*.py        figure generators;  measure_*.py   latency, memory, throughput
  experiments/         the launch scripts that produced results/ (see its README)
results/    per-question records behind the generated tables and figures (63 runs, 98 MB)
docs/preregistration/  the two pre-registration notes, written before results were read
data/README.md         how to download the four benchmarks
paper/                 camera-ready paper and supplementary material (PDF)
```

**Nothing is trained for the main results.** Every selection rule is training-free and
every model is a frozen public checkpoint, so there are no weights to distribute. The
optional learned controller and trained selector (supplement) are trained with
`eval/train_glance.py` and `eval/train_selector.py`.

## Installation

Python 3.10. The reported runs used PyTorch 2.7.1 (CUDA 12.6) and Transformers 4.55.4.

```bash
git clone https://github.com/m-ferdaus/glance.git
cd glance
pip install -r requirements.txt            # full pipeline (GPU)
# or, to rebuild the tables and figures only (CPU):
pip install -r requirements-analysis.txt
```

## Reproduce the paper's tables and figures (CPU, about 30 seconds)

```bash
bash scripts/reproduce_tables.sh
```

This reads the per-question records in `results/` and writes `outputs/`. Expected tail
of the output:

```
tables : s_bolt_alpha.tex s_cells.tex s_e2e.tex s_hard.tex s_pairs.tex s_pooled.tex s_sotafull.tex s_sotastats.tex t1_sota.tex t_natural.tex t_redraw.tex
figures: active_efficiency.png fig4_camera.png fig_axes_camera.png fig_cost_camera.png needle_pareto.png nextqa_pareto.png
--- headline numbers (paper abstract)
\def\EQnat{3.4}
\def\PXcost{4.4}
\def\TOcells{30}
\def\TOcomp{3}
\def\TOnonzero{4}
\def\TOsurv{0}
\def\TOtested{24}
```

We checked the release before publishing it. All 11 tables and `camera_numbers.tex`
(the 124 numbers quoted in the text) came out byte-identical to the files used to
typeset the camera-ready paper. The 6 figures came out pixel-identical. The output was
the same with NumPy 1.24 / SciPy 1.9 and with NumPy 2.2 / SciPy 1.15.

| Paper element | Output of `reproduce_tables.sh` | Needs GPU |
|---|---|---|
| Fig. 2, cost axis (needle accuracy vs. wall-clock time) | `outputs/figs/fig_cost_camera.png` | no |
| Table 1, natural long video (accuracy and latency) | `outputs/camera_tables/t_natural.tex` | no |
| Fig. 3, NExT-QA and recall vs. chance | `outputs/figs/fig4_camera.png` | no |
| Table 2, published rules at matched budget | `outputs/camera_tables/t1_sota.tex` | no |
| Table 3, the protocol drawn twice | `outputs/camera_tables/t_redraw.tex` | no |
| Every number quoted in the text | `outputs/camera_numbers.tex` | no |
| Supp. Figs. S1-S4 | `nextqa_pareto`, `needle_pareto`, `active_efficiency`, `fig_axes_camera` | no |
| Supp. Tables S15, S16, S23, S24, S27-S30 | `s_bolt_alpha`, `s_sotafull`, `s_pooled`, `s_cells`, `s_hard`, `s_sotastats`, `s_pairs`, `s_e2e` | no |
| Supp. Table S11 and the three pre-registered rounds | `results/restrade.json`, `mixres.json`, `sched.json` | no |
| Supp. Table S31, storage format | `python scripts/probe_format.py` (reads the videos) | no, needs data |
| Fig. 1, a real stream | `python scripts/make_fig1_story.py` (needs NExT-QA) | yes |

The remaining supplementary tables come from earlier analysis rounds. They are typeset
directly in the supplement, and their records and analysis scripts are not part of
this release. The runners and launch scripts here regenerate the underlying runs.

## Running the experiments (GPU)

### 1. Models and data

| Artifact | Identifier | Use |
|---|---|---|
| Answering VLM (main) | `Qwen/Qwen2-VL-7B-Instruct` | frozen, bf16, multiple-choice scoring |
| Answering VLMs (Supp.) | `Qwen/Qwen2.5-VL-7B-Instruct`, `llava-hf/llava-onevision-qwen2-7b-ov-hf`, `llava-hf/llava-1.5-7b-hf` | frozen, inference only |
| Relevance front-end | `openai/clip-vit-large-patch14` at 112 px | frozen; one score shared by every rule |
| Front-end sensitivity (Supp.) | `google/siglip-base-patch16-224`, `openai/clip-vit-base-patch32` | frozen |
| Benchmarks | NExT-QA (MC), Video-MME (medium + long), MLVU dev (needle, count, order, anomaly), EgoSchema subset | see [data/README.md](data/README.md) |

Nothing is redistributed. Each model and dataset keeps its original license. Download the
models once, for example `huggingface-cli download Qwen/Qwen2-VL-7B-Instruct`. The
launch scripts then run with `HF_HUB_OFFLINE=1`.

### 2. Check the setup

```bash
python scripts/check_policies.py    # CPU, < 1 s: every rule returns a valid frame set
CUDA_VISIBLE_DEVICES=0 python scripts/smoke_test.py   # GPU + NExT-QA: full path on 4 questions
```

`check_policies.py` ends with `all 13 rules passed the index contract; chance hit rate = 0.11`.

### 3. One experiment

```bash
# NExT-QA: uniform grid vs. GLANCE vs. the published rules, six budgets
python eval/run_videoqa.py --dataset nextqa --n 600 --seed 0 --budgets 1,2,4,8,16 \
    --policies uniform,uniform_mid,relevance,aks00,adardkey,qframe,bolt25 --out results/my_nextqa

# the needle-in-a-haystack protocol (150 streams, 8 distractors each)
python eval/run_needle.py --n 150 --seed 0 --distractors 8 --budgets 1,2,4,8,16,32 \
    --policies uniform,random0,relevance,aks00,adardkey,qframe,bolt25 --out results/my_needle
```

Each run writes `records.jsonl`, with one line per (question, policy, budget). Long-video
runs split across GPUs with `--shard i/N`, and the shards merge by question id.

### 4. Everything in `results/`

`scripts/experiments/` holds the launch scripts that produced each directory in
`results/`. [scripts/experiments/README.md](scripts/experiments/README.md) maps every
directory to its command. `run_core.sh` covers the runs whose commands were not saved
at the time. It was reconstructed from the run logs and checked against the shipped
records: for every benchmark directory it selects exactly the same questions. Use `PY=/path/to/python` to choose the interpreter. Results land in `results/`,
where `reproduce_tables.sh` reads them.

## Selection rules

All rules see the same candidate pool, the same CLIP relevance score and the same frame
budget K. Only the rule differs.

| Rule in the paper | `--policies` | Setting |
|---|---|---|
| Uniform grid, endpoints | `uniform` | `linspace(0, T-1, K)` |
| Uniform grid, bin midpoints | `uniform_mid` | frame k at (k + 0.5) T / K; "uniform" in the tables is the stronger of the two grids per budget |
| Random (chance control) | `random0` ... `random4` | fixed per-question seed |
| **GLANCE-rel** (ours) | `relevance` | top-K relevance with a minimum gap of 0.34 T / K |
| GLANCE with diversity | `relevance_div` | MMR, lambda = 0.5 |
| GLANCE-causal (streaming, no look-ahead) | `relevance_causal` | observation phase + budget-paced threshold |
| AKS (adapted) | `aks00` ... `aks32` | split threshold 0 to 3.2; chosen on the dev half, reported on the test half |
| AdaRD-key (adapted) | `adardkey` | relevance + log-det diversity, lambda = 1, coverage fallback below 0.30 |
| Q-Frame (adapted) | `qframe` | multi-resolution tiers 2 / 1 / 0.5 under a **token** budget |
| BOLT | `bolt25`, `bolt30` | inverse transform sampling as in the official code; alpha 2.5 (NExT-QA, EgoSchema), 3 (Video-MME, MLVU) |

The published rules are ported onto the shared CLIP score. The paper's conclusions are
about these rules, not about the original systems with their own scorers. Supp. Sec. S20
describes each port.

## Protocol details

- **Candidate pools.** NExT-QA uses 2 fps and at most 128 frames. Video-MME, MLVU and
  EgoSchema use 1 fps and at most 180 frames. A longer video is subsampled evenly over
  its whole length, never truncated. The needle stream has 9 clips x 24 frames = 216
  frames. Videos are decoded from the distributed H.264 MP4 files with OpenCV.
- **Answering.** Multiple choice, scored by the VLM's option likelihood. Each frame is
  capped at 144 vision tokens. Open-ended transfer (`run_open.py`, `run_needle.py --open`)
  removes the options from both the answer and the query.
- **Statistics** (`eval/camera_stats.py`). The unit is the question: its budgets are
  averaged into one paired difference. Tests use 20,000 sign-flip permutations,
  intervals use 2,000 question-level bootstrap resamples (seed 0), and multiple testing
  is controlled with Benjamini-Hochberg within each table. Equivalence uses Schuirmann's
  TOST at alpha = .05. Tuned choices (AKS threshold, which uniform grid) are made on the
  dev half of a hash-parity split and reported on the held-out half.
- **Determinism.** Selection is deterministic given the pool, and VLM answers use greedy
  scoring, so reruns of a cell should reproduce its records up to GPU kernel
  nondeterminism. Random baselines use fixed per-question seeds and are reported as the
  mean of three draws. Decode timings depend on host load; `results/e2e_timing/e2e.json`
  records the GPU, library versions and load average of the timed run
  (`scripts/measure_e2e.py`).

## Compute

All runs used NVIDIA A100 80GB GPUs, one GPU per run.
The run logs for the 58 GPU result directories shipped here add up to **39 GPU-hours**.
This is the sum of per-run wall-clock times, and some runs shared a GPU. The longest
single run was the Video-MME random baselines (1,000 questions, 3.3 h). A typical
NExT-QA or needle run with two policies takes 0.4 to 0.8 h. Peak GPU memory stays
below 17.5 GiB at every budget (the Qwen2-VL-7B weights alone take 16.3 GiB).

## Citation

```bibtex
@inproceedings{ferdaus2027frames,
  title     = {Frames Are Not Free: Auditing the Cost of Question-Conditioned
               Frame Selection for Video {VLMs}},
  author    = {Ferdaus, Md Meftahul and Sarkar, Md Rasel and Dam, Tanmoy and
               Anavatti, Sreenatha},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of
               Computer Vision (WACV)},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). The benchmarks and pretrained
models are not part of this repository and remain under their own licenses and terms of
use. The BOLT, AKS, AdaRD-key and Q-Frame rules are reimplemented from their papers (and
from the official BOLT code for its sampling step). Please also cite those works when
you use these ports.
