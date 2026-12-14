# Pre-registration: the count/resolution trade (written before results were read)

Timestamp: written immediately after launching `scripts/launch_restrade.sh`,
before any record file was inspected.

## Hypothesis
On a localization task, a token budget is better spent on more frames at lower
resolution than on fewer frames at full resolution, because a contiguous target
is intersected more often by more draws. Q-Frame exploits this at a fixed 1.25x
frame count; the trade has never been swept.

## Design
Needle protocol, n=150, budgets K in {1,2,4,8,16,32}. Given a budget of K frames'
worth of tokens, encode n = K/tier frames at `tier` x baseline resolution, chosen
by top-n relevance with NO temporal gap. tier in {2.0, 1.0, 0.5, 0.25, 0.125}.
Control arm: the same sweep on a uniform grid (`ures*`), which decides whether any
gain belongs to the trade or to question-conditioned selection.

## Selection rule for the reported number
`tier` is chosen on the DEV half (hash-parity split of question uid, the same
split used in Supp. Held-Out Selection) and the number is reported on the TEST
half. No per-budget tier tuning: one tier for the whole curve.

## Success criteria, fixed in advance
1. PRIMARY: the DEV-chosen tier, evaluated on TEST and pooled over budgets, beats
   BOTH AKS (at its best threshold) and Q-Frame, each by a paired test on
   item-matched questions.
2. The uniform control must NOT match the gain, otherwise the effect is about
   frame count alone and is not a result about selection. If the control does
   match, that is itself the finding and will be reported as such.
3. Any win must then replicate on at least one natural long-video benchmark
   (MLVU localizable or Video-MME) before it is claimed in the abstract.

## What gets reported if it fails
The negative result, in the same appendix, stating that the trade was swept and
did not beat the published selectors. The paper's thesis does not depend on
winning; it depends on the accounting being right.

---

# Round 2 (written before any round-2 result was read)

## What round 1 established
A uniform resolution tier does NOT beat Q-Frame (TEST pooled .648 vs .671,
p=0.154), though it beats the uniform-grid control by +9.4 points (p=3e-05), so
the trade is real but its shape matters. The sweep shows an interior optimum:
recall rises monotonically .120 -> .618 across tiers while accuracy peaks at
tier 0.5 and falls, r(recall, accuracy) = -0.64. Q-Frame sits near the accuracy
optimum with a MIXED allocation (a sharp head plus a cheap tail) rather than at
the recall maximum.

## Round-2 hypothesis
The allocation SHAPE, not the average tier, is the operative variable, and
Q-Frame's defaults (head fraction 0.5, tiers 2.0/1.0/0.5) were not chosen for this
setting. A mixed allocation centred on the measured optimum should beat them.

## Design
Head/tail allocation: n_hi frames at tier_hi, the remainder at tier_lo, filling
the same token budget, selected by top-n relevance with no gap. Five configurations
only, fixed now:
  A (hi 1.0, lo 0.5,  head 0.50)   centred on the observed optimum
  B (hi 1.0, lo 0.5,  head 0.25)   mostly cheap frames, small sharp head
  C (hi 2.0, lo 0.5,  head 0.25)   Q-Frame tiers, smaller head
  D (hi 1.0, lo 0.25, head 0.50)   cheaper tail
  E (hi 2.0, lo 1.0,  head 0.50)   conservative

## Reporting rule
The configuration is chosen on the DEV half and reported on TEST, exactly as in
round 1. Five configurations is the whole search; no further variants will be run
against this test half.

## Success criterion
Beat Q-Frame on the TEST half, pooled over budgets, by a paired test. If it wins,
it will be reported as what it is -- evidence that the allocation shape is a
tunable axis worth several points and that published defaults are not optimal --
and NOT as a new selection rule.
