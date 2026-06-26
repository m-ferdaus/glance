# Frames Are Not Free: Budgeted Streaming Video Understanding by Glancing Where the Question Looks

Anonymous code release for the WACV submission. This repository contains the full
implementation, evaluation harness, and the **needle-in-a-haystack streaming
protocol** introduced in the paper.

**Training-free, question-conditioned frame selection (`Glance`) for budgeted video
VLMs.** Given a fixed frame budget, the policy scores every candidate frame by its
agreement with the question using a frozen image--text encoder and glances only at
the most relevant frames; the expensive VLM encodes only those. We report accuracy
versus compute Pareto curves.

## What is here
```
src/      core method and models
  video_io.py          video decode (incl. seek decode for long video) + cheap motion/drift signals
  frontend.py          frozen CLIP front-end: per-frame embeddings, question relevance, drift
  policies.py          selection policies: uniform, motion, diversity, relevance, relevance+div,
                       hybrid, adaptive (peakedness-gated), coverage
  video_vlm.py         Qwen2-VL / Qwen2.5-VL runner (MC scoring, exact vision-token cost, FastV hook)
  llava_ov_runner.py   LLaVA-OneVision runner (different architecture)
  glance_controller.py learned streaming GRU controller (REINFORCE) [appendix]
  trained_selector.py  supervised frame-utility selector (SeViLA-style baseline)
  fastv.py             FastV visual-token pruning, reimplemented for Qwen2-VL and Qwen2 LLMs
  flops.py             unified vision+LLM FLOPs model (FastV-aware)

eval/     datasets + experiment runners + analysis
  nextqa.py egoschema.py videomme.py mlvu.py     dataset loaders (MC, with task/duration tags)
  run_videoqa.py        main harness: run any policy at any budget on any dataset
  run_needle.py         the streaming needle-in-a-haystack protocol (our new benchmark)
  run_active.py / run_active_needle.py   closed-loop active glancing rollouts
  run_efficiency.py     matched-FLOPs bake-off (selection vs FastV vs composition)
  train_glance.py gen_utility.py train_selector.py   training scripts (controller / selector)
  pareto.py active_analysis.py efficiency_analysis.py sweep_analysis.py adaptive_analysis.py   analysis + figures

scripts/  smoke tests, figure generators, latency benchmark, FastV correctness test
paper/    the paper (anonymous), LaTeX source, and figures
RESULTS.md   a full log of every experiment, numbers, and how to reproduce it
data/     dataset download instructions (videos are NOT redistributed here)
```

## Setup
```bash
pip install -r requirements.txt
```
Models are loaded from the Hugging Face hub on first use:
`Qwen/Qwen2-VL-7B-Instruct`, `Qwen/Qwen2.5-VL-7B-Instruct`,
`llava-hf/llava-onevision-qwen2-7b-ov-hf`, `openai/clip-vit-large-patch14`.
A single ~80 GB GPU is sufficient; everything except the optional learned
controller/selector is training-free.

## Quick start
```bash
# 1) download a dataset (see data/README.md), e.g. NExT-QA into data/nextqa/
# 2) smoke test the whole pipeline
python scripts/smoke_test.py

# 3) the core experiment: selection vs uniform at matched budgets
python eval/run_videoqa.py --dataset nextqa --n 300 \
    --policies uniform,relevance,relevance_div --budgets 1,2,4,8,16 --out results/nextqa
python eval/pareto.py results/nextqa

# 4) the streaming needle protocol (our benchmark)
python eval/run_needle.py --n 150 --distractors 8 --out results/needle
python eval/pareto.py results/needle

# 5) closed-loop active glancing
python eval/run_active.py --dataset nextqa --n 300 --out results/active
python eval/active_analysis.py results/active

# 6) efficiency bake-off vs FastV (matched FLOPs) + composition
python eval/run_efficiency.py --dataset videomme --n 200 --out results/eff
python eval/efficiency_analysis.py results/eff
```
Set `CUDA_VISIBLE_DEVICES`, and `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` once models
are cached. FastV runs use bfloat16 + eager attention (fp16+eager overflows).

`RESULTS.md` lists the exact command and numbers for every result in the paper.

## The needle-in-a-haystack protocol
`eval/run_needle.py` builds a controlled long, redundant stream by embedding one
localizable clip (the "needle") among `D` distractor clips, and reports accuracy and
**needle-recall** (the fraction of the needle's frames a policy chose to glance).
It is fully reproducible from the public source datasets (no extra data to host).

## Citation
This is an anonymous submission under double-blind review; author information is
withheld. If you use this code or the needle-in-a-haystack protocol, please cite:

```bibtex
@inproceedings{anonymous2027framesnotfree,
  title     = {Frames Are Not Free: Budgeted Streaming Video Understanding
               by Glancing Where the Question Looks},
  author    = {Anonymous},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications
               of Computer Vision (WACV)},
  year      = {2027},
  note      = {Under review}
}
```
A de-anonymized citation will be provided upon acceptance.

## License
Code released under the MIT License (see `LICENSE`). Datasets and pretrained models
are governed by their respective original licenses (see `data/README.md`).
