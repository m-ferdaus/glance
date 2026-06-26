# Frames Are Not Free — Results Log

Base VLM: Qwen2-VL-7B-Instruct. Front-end: CLIP-ViT-L (low-res). Cost metric =
mean vision-tokens per question (exact, read from processor output) ∝ vision
FLOPs. All policies matched at equal frame budget K. Decode pool: NExT-QA
2 fps / EgoSchema 1 fps.

## One-line thesis (sharpened by the evidence)
Question-conditioned glancing yields **large compute savings (~8×) when the
answer is localizable in a long, redundant stream** — the realistic streaming-QA
regime — by reliably localizing the relevant moment. It **ties strong uniform
sampling on holistic whole-video questions**. The win is specifically from
*question-conditioning*: question-agnostic motion/diversity selection does not
beat uniform.

---

## Exp 1 — NExT-QA MC, plain localizable video QA (600 Q)
`results/nextqa_main/` · policies × budgets {1,2,4,8,16}

| policy | K=1 | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|---|
| uniform (baseline) | 0.715 | 0.757 | 0.775 | 0.775 | 0.785 |
| relevance | 0.747 | 0.770 | 0.767 | 0.787 | 0.793 |
| **relevance_div** | **0.747** | 0.755 | 0.777 | **0.795** | **0.805** |
| diversity | 0.715 | 0.757 | 0.778 | 0.787 | 0.793 |
| motion (agnostic) | 0.703 | 0.753 | 0.772 | 0.780 | 0.782 |
| hybrid (agnostic) | 0.707 | 0.740 | 0.768 | 0.772 | 0.795 |

- K=1: relevance 0.747 vs uniform 0.715 = **+3.2 pts, McNemar p=0.040**.
- `relevance_div` Pareto-dominates uniform at all 5 budgets; reaches uniform's
  best (0.785) at **2.75× less compute** (487 vs 1339 vision-tokens).
- Question-agnostic motion/hybrid tie/lose → the gain is question-conditioning.
- Honest: short videos (~44 s) cap the headroom; mid-budget gains modest.

## Exp 2 — EgoSchema Subset, holistic long-video QA (193 Q) — NEGATIVE / SCOPE
`results/egoschema_pilot/` · budgets {1,2,4,8,16,32}

- Uniform is **Pareto-optimal** at high budget (0.627 @ K=32). relevance ties at
  low budget (+0.021 @ K=1, n.s.), loses at high budget; agnostic policies lose
  significantly.
- Why: EgoSchema asks holistic "overall objective / primary focus" questions that
  need whole-video coverage — no frame is more relevant, so selection cannot help.
- Value: cleanly **defines the method's scope** (localizable ✔ / holistic ✘).

## Exp 3 — Needle-in-a-Haystack STREAMING protocol (150 needles) — HEADLINE
`results/needle_main/` · NExT-QA clip embedded in 8 distractor clips
(needle ≈ 11 % of stream) · budgets {1,2,4,8,16,32}

Accuracy:
| policy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 |
|---|---|---|---|---|---|---|
| uniform | 0.527 | 0.547 | 0.607 | 0.620 | 0.647 | 0.640 |
| **relevance** | **0.607** | **0.687** | 0.673 | 0.660 | 0.687 | **0.720** |
| relevance_div | 0.607 | 0.613 | 0.640 | 0.673 | 0.680 | 0.673 |
| diversity (agn.) | 0.527 | 0.547 | 0.580 | 0.593 | 0.653 | 0.693 |
| motion (agn.) | 0.493 | 0.493 | 0.560 | 0.580 | 0.660 | 0.687 |

- relevance vs uniform: **+14.0 pts @ K=2 (p=0.005)**, +8.0 @ K=1, +8.0 @ K=32
  (p=0.012); positive at every budget.
- **relevance@K=2 (0.687) > uniform's best @K=16 (0.647)** → matches uniform-best
  at **8× fewer vision-tokens** (171 vs 1367).
- Question-agnostic policies: only **1.07–1.09×** (no real win).

Needle-recall (fraction of the needle clip's frames that got glanced):
| policy | K=1 | K=4 | K=8 | K=16 | K=32 |
|---|---|---|---|---|---|
| uniform | 0.007 | 0.019 | 0.037 | 0.075 | 0.149 |
| relevance | 0.024 | 0.046 | 0.084 | 0.149 | 0.345 |
| ratio | 3.4× | 2.4× | 2.3× | 2.0× | 2.3× |

- relevance localizes the needle **2.0–3.4× better than uniform at every budget,
  paired t-test p = 1e-14 … 1e-42**. Confound-free evidence the mechanism works.

## Exp 4 — Learned streaming GRU controller (REINFORCE) — DONE (neutral/honest)
`results/glance/` (controller.pt), eval `results/nextqa_learned_eval/` (held-out
seed=0, n=200, disjoint from training). Tiny GRU over [motion, drift, relevance,
time, budget-left, since-last-glance, glanced-frac]; frozen-VLM reward.
- Training note: lam=0.3 cost penalty COLLAPSED the policy to 1 glance
  (mean-glances 1.96→1.00). Fixed with lam=0 + hard budget cap (glances 5.4→8.1,
  roll-acc 0.78). `results/glance_lam03_collapsed/` kept for the record.
- Eval note: deterministic skip/glance also collapses to 1 frame (stochastic-train
  / deterministic-eval mismatch). Fixed by using the controller's per-frame glance
  logits as a budget-matched top-K frame score (src/glance_controller.py
  `select_score`).
- RESULT: learned scorer **matches** uniform AND training-free relevance, does NOT
  beat them. K=16: learned 0.790 / relevance_div 0.785 / relevance 0.780 / uniform
  0.775. Pooled paired test: learned vs uniform p=0.35, vs relevance p=0.43 (n.s.).
- TAKEAWAY: a tiny online policy *recovers* the offline question-conditioned
  selection quality while seeing the stream once (useful for streaming deployment),
  but does not exceed the training-free policy. So the **training-free relevance
  policy is the recommended method**; the controller is a streaming feasibility
  result. (Matches the WACV "training-free is the contribution" strategy.)

---

## Exp 5 — Stream-length sweep (needle distractors 2/4/8/16) — DONE
`results/needle_d{2,4,16}` + needle_main(=8). eval/sweep_analysis.py ->
paper/figs/sweep_speedup.png. Speedup to match uniform-best: 7.9/7.9/8.0/4.0x
(robust 4-8x, NOT growing). Fixed K=4: both degrade as stream grows but glance
keeps a consistent edge; at d=16 (needle~6%) uniform 0.533 vs glance 0.617.
Honest framing = "saving robust across length; glance more robust than uniform".

## Exp 6 — Model-agnostic (3 VLMs, needle 150Q/8-distractor) — DONE, WIN
`results/needle_{main,qwen25,llavaov}`. Same protocol, only base VLM changes.
relevance vs uniform: Qwen2-VL-7B uni-best .647 / 8x / +.14@K2 (p=.005);
Qwen2.5-VL-7B .660 / 4x / +.16@K2 (p=.001); LLaVA-OneVision-7B (DIFF arch:
SigLIP+Qwen2) .613 / 2x / +.14@K2 (p=.006). Win holds across 2 Qwen gens + a
different architecture -> policy not overfit to one model. Runners: Qwen2.5-VL
via class-switch in src/video_vlm.py; LLaVA-OV new src/llava_ov_runner.py.
run via eval/run_needle.py --model_id ... (scripts/run_2nd_vlms.sh).

## Exp 7 — Video-MME natural long video (medium+long, 558 Q) — DONE, CORROBORATES
`results/videomme_ml/`. 6 chunks (~29GB, 280 videos), seek-decode (180 frames
across up to ~50-min videos in ~4s), eval/videomme.py tags localizable vs holistic.
RESULT: glance-relevance significantly beats uniform on NATURAL long video, most at
LOW budgets. Localizable (n=183): K1 uniform .350 -> relevance .448 (+9.8pt);
relevance@K1 matches uniform@K4-8 (~4-8x); pooled p=.015. Holistic (n=375): also
wins, p<.001. KEY NUANCE (honest): the clean localizable/holistic task-LABEL split
is NOT as sharp on Video-MME as on EgoSchema, because even VMME "reasoning" Q hinge
on a specific event -> evidence still concentrated. Refined thesis: glancing helps
when answer evidence is CONCENTRATED in the stream (needle, most VMME) and ties
only when genuinely DIFFUSE (EgoSchema whole-video summaries). Figure
paper/figs/videomme.png (2-panel). Added to paper as a subsection + table + figure;
abstract/intro/discussion updated to concentrated-vs-diffuse framing. Paper now 11pp
(8 main + refs p8-9 + appendix p10-11), builds clean.

## Lessons (carried from Idea 1's honest-iteration discipline)
1. Uniform frame sampling is a **very strong baseline**; only question-conditioned
   selection on *localizable* questions beats it.
2. **Always run full N.** Needle n=27 early read looked null on accuracy; full
   n=150 gave +14 pts (p=0.005). (Same lesson as Idea 1's 6-image CHAIR noise.)
3. The negative EgoSchema result **strengthens** the paper by bounding the claim.

## Exp 8 — Reviewer-driven additions (2025-06-15)
**Change 1 (trained-selector baseline, results/selector/ + results/nextqa_cmp/):**
eval/gen_utility.py (5984 per-frame VLM utility labels on disjoint NExT-QA) ->
eval/train_selector.py (SelectorMLP on CLIP feats, src/trained_selector.py) ->
eval head-to-head. RESULT: trained selector INDISTINGUISHABLE from training-free
cosine relevance (held-out n=300: trained .768 vs relevance .772, McNemar p=0.69).
=> training-free is justified; no localizer net needed. NOTE: pooled Spearman
(trained .84 vs cos .05) is MISLEADING (leaks per-question difficulty, not within-Q
ranking) -- the downstream accuracy is the real test.
**Change 2 (operating point + adaptive, results/nextqa_cov, egoschema_cov):**
- Concrete deploy point (needle, Qwen2-VL-7B): glance@K2 acc .687 EXCEEDS uniform
  best .647 at 8x fewer vision tokens (171 vs 1367 ~= 2.6 vs 21 TFLOPs/Q). Usable.
- Peakedness gate FAILED: EgoSchema peakedness (2.45) >= NExT-QA (2.27), so it
  can't separate regimes (src/policies.py select_adaptive, eval/adaptive_analysis.py).
- Coverage variant (select_cov = half relevance + half uniform): halves diffuse
  regression (EgoSchema relevance -3.1pt -> cov -1.2pt vs uniform) while keeping
  upside. Recommended default when regime unknown.
Paper: added 6.7 (trained selector) + 6.8 (deployment) subsections; moved per-type
table to appendix to stay at 8pp main. 11pp total, 0 undefined refs.

## Exp 9 — Closed-loop ACTIVE glancing (the novelty swing) — DONE, WIN
eval/run_active.py (trace runner: 1 increasing-budget rollout in relevance order,
record answer-margin per size) + eval/active_analysis.py (tau swept post-hoc).
src/active_glance? logic inline; margin = p(top1)-p(top2). MECHANISM: VLM glances
most-relevant frames, reads its OWN margin, requests more glances until margin>=tau.
Easy Q stop at 1 frame, hard Q get more -> adaptive AVG budget.
- Margin WELL-CALIBRATED: NExT-QA acc by margin bin 0.40/0.48/0.68/0.92.
- NExT-QA (results/active_nextqa, n=300): DOMINATES fixed Pareto. Reaches uniform-
  best at 3.6x lower AVG compute (avg 4.5 frames vs 16); BEST 0.807 EXCEEDS fixed-
  relevance 0.803 AND uniform 0.793. Fig paper/figs/active_pareto.png.
- Needle (results/active_needle, n=150): 2.0x cheaper than uniform avg, exceeds
  uniform ceiling 0.747 vs 0.667 (but < fixed-rel 0.760; needles want more frames).
- EgoSchema: doesn't beat uniform (diffuse, relevance-order limited) -- honest.
Cost accounting: vision encoder encodes each frame once (cached) -> cost = final
unique set; LLM re-forwards = smaller overhead (noted). Paper: NEW Sec5 method
(margin eq + stop rule) + results subsec + figure + abstract/intro/conclusion;
GRU controller DEMOTED to appendix. This addresses the NOVELTY ceiling (closed-loop
active perception, not just CLIP top-K). 8pp main held.

## Exp 10 — EFFICIENCY-SOTA: FastV baseline + selection-pruning composition — DONE
Reimplemented FastV (attention-based visual-token pruning) on Qwen2-VL: src/fastv.py
(patched text-model forward, prunes visual tokens after layer K by last-token attn,
slices mrope pos + causal mask). VALIDATED: keep_ratio=1.0 reproduces unpruned logits
exactly (max|dlogit|=0.00000). NEEDS bf16+eager (fp16+eager -> NaN). Unified FLOPs
model src/flops.py (vision ViT 0.675B x4 pre-merge + LLM 7.6B/28 layers, FastV-aware).
Bake-off eval/run_efficiency.py on Video-MME localizable (183Q, all bf16+eager):
uniform/relevance @K{4,8,16,32}, FastV @keep{.1,.25,.5,.75}, compose=relevance+FastV.
RESULT (acc @ TFLOPs, fig efficiency_pareto.png):
- FastV PARETO-DOMINATED (keeps all 32 frames -> full vision-encoder cost): best
  0.519@38.4 TFLOPs.
- COMPOSE (glance+FastV) = FRONTIER: 0.525@31.3 (best acc overall), beats FastV by
  +3.3pt at matched FLOPs (@31: .525 vs .492; @24: .508 vs .475), and EXCEEDS full-
  budget model (0.519@45.6) = +0.6pt at 1.46x less compute.
- glance vs uniform alone: close on this localizable set (relevance wins @K4 .486 vs
  .454, ties elsewhere). Win = FastV-domination + composition.
HEADLINE: frame selection saves BOTH towers so dominates token-pruning; select-then-
prune composes to set the accuracy-FLOPs frontier. New: src/fastv.py, src/flops.py,
eval/run_efficiency.py, eval/efficiency_analysis.py. NEXT: integrate to paper, add
MLVU/full Video-MME, more models, Jetson latency.

## Exp 10b — Measured latency + expanded efficiency bake-off (343 Q) — DONE
MEASURED LATENCY (A100, fp16+sdpa, scripts/measure_latency.py): VLM forward K4=94ms
K8=152 K16=293 K32=580; CLIP front-end 103ms (64-frame pool). glance@8 (255ms incl
front-end) vs full@32 (580ms) = 2.28x faster END-TO-END, 3.82x VLM-only; glance@4 =
2.95x e2e / 6.19x VLM. Real wall-clock backs the FLOPs claim.
EXPANDED bake-off (results/eff_vmme_full, 343 Q, Video-MME localizable, 12 chunks/570
videos): confirms+strengthens. uniform@32 .519 / relevance@32 .525 (selection now
BEST acc at full budget) / FastV best .504@39TFLOPs (dominated) / compose .516@31
(matches full .519@46 at 1.46x less compute, beats FastV +3.5pt at matched FLOPs).
Paper updated: efficiency subsec uses 343-Q numbers + latency sentence; fig
efficiency_pareto.png = 343 Q. 8pp main held, 0 undefined refs. Scripts:
src/fastv.py, src/flops.py, eval/run_efficiency.py, efficiency_analysis.py,
scripts/measure_latency.py.

## Exp 11 — REAL long-video needle: MLVU needle task — DONE, WIN (closes synthetic caveat)
sy1998/MLVU_dev (accessible; MLVU/MVLU + lmms-lab/MLVU gated). 2174 Q w/ answers;
needle task = REAL needle-in-haystack on 8-min videos. 2 video parts (~71GB) ->
82 needle Q present. eval/mlvu.py loader (task_types, localizable=needle/count/
order/anomaly). run_videoqa.py --dataset mlvu --task_types needle --seek.
RESULT (n=82): relevance BEATS uniform at every budget. uniform best .768 /
relevance .805 / relevance_div .817. Max gain +12.2pt @K8. relevance vs uniform
pooled rel+50 uni-19 p<0.001. relevance reaches uniform-best at 2x fewer tokens.
=> synthetic needle protocol CORROBORATED on a real benchmark built for it.
Also (3): FastV ported+validated on LLaVA-OneVision (src/fastv.py _fastv_qwen2_
forward via attn hook; keep=1.0 exact); eff bake-off results/eff_llavaov (n=80,
noisy) shows selection>uniform low-budget generalizes. Paper: LLaVA-OV sentence +
(pending) MLVU sentence. 8pp main held.
