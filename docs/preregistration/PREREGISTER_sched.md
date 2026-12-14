# Pre-registration: budget-dependent resolution schedule (round 3)

Written before the fresh needle set was generated and before any round-3 result
was read.

## Why a THIRD round is legitimate after two failures
Rounds 1 and 2 (PREREGISTER_restrade.md) closed with "no further variants will be
run against this test half", and that stands: the needle split used there is burnt
and is not reused. This round uses
  * a FRESH needle draw (seed 1, so different needles and different distractors),
    split into dev/test by hash parity, for tuning and for the primary test; and
  * MLVU localizable and Video-MME, which no round of the search has ever touched,
    as independent confirmation.
If the schedule wins on the fresh needle test half but not on MLVU or Video-MME,
that is reported as a needle-specific effect, not as a general improvement.

## The hypothesis, and why it is not fishing
The crossover is measured, not guessed. On the original needle set Q-Frame beats
AKS at K<=8 (+6.0, +0.7, +1.3, +3.3 points) and loses at K>=16 (-1.3, -0.7).
AKS's best threshold there is s_thr=0, its TOP limit, so AKS on this protocol is
plain top-K with no temporal gap; Q-Frame is the same ranking plus a resolution
trade. The trade therefore pays at small budgets and stops paying at large ones,
which is round 1's interior optimum (accuracy peaks at tier 0.5 and falls while
recall keeps rising, r=-0.64) seen along the budget axis instead of the tier axis.
Both published methods fix the trade: Q-Frame at one head fraction, our round 1 at
one tier for the whole curve. Nobody has made it a function of the budget.

## The rule
SCHEDRES: given a budget of K frames' worth of tokens, encode n = K/tau(K) frames
at tau(K) x the baseline resolution, chosen by top-n relevance with no temporal
gap. tau(K) = clip(a + b*log2(K), 0.25, 1.0).

## Candidates, fixed now (four, plus the two published anchors)
  S1  a=0.45, b=0.11   tau: .45 .56 .67 .78 .89 1.00
  S2  a=0.50, b=0.10   tau: .50 .60 .70 .80 .90 1.00
  S3  a=0.35, b=0.13   tau: .35 .48 .61 .74 .87 1.00
  S4  a=0.60, b=0.08   tau: .60 .68 .76 .84 .92 1.00
Four is the whole search. No further schedules will be run against this test set.

## Reporting rule
The schedule is chosen on the FRESH dev half and reported on the FRESH test half,
then on MLVU and Video-MME without any further tuning.

## Success criteria
1. PRIMARY: beats both AKS (at its best threshold) and Q-Frame on the fresh needle
   TEST half, pooled over budgets, by a paired test.
2. CONFIRMATORY: does not lose on MLVU localizable or Video-MME.
Failing 1, the negative result is reported and the search stops for good.

## What this would and would not be
If it wins, the contribution is the SCHEDULE, not a new ranking rule: the ranking
is plain top-K relevance, which is what AKS reduces to here. We would describe it
as evidence that the count/resolution trade should vary with the budget, and that
published methods leave points on the table by fixing it. It would not be presented
as a new selector.
