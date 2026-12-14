#!/bin/bash
# Regenerate every table, statistic and data figure of the camera-ready paper and
# supplement from the per-question records in results/. CPU only, about 30 s.
#
#   outputs/camera_numbers.tex   every number quoted in the text (LaTeX macros)
#   outputs/camera_tables/       Tables 1-3 of the paper, Supp. tables S-cells .. S-e2e
#   outputs/figs/                Figs. 2-3 of the paper, Supp. two-axes, needle,
#                                NExT-QA and active-glancing figures
#   results/*.json               the statistics behind them
#
# Run from anywhere:  bash scripts/reproduce_tables.sh
set -e
cd "$(dirname "$0")/.."      # repository root
PY=${PY:-python}
mkdir -p outputs/logs

$PY eval/camera_stats.py              > outputs/logs/camera_stats.log
$PY eval/camera_tables.py             > outputs/logs/camera_tables.log
$PY scripts/make_camera_figs.py       > outputs/logs/camera_figs.log
$PY scripts/make_needle_fig.py        > outputs/logs/needle_fig.log
$PY scripts/make_nextqa_fig.py        > outputs/logs/nextqa_fig.log
$PY scripts/make_combined_fig.py      > outputs/logs/active_fig.log
# the three pre-registered rounds (Supp., "What happens when the protocol is redrawn")
$PY eval/restrade_analysis.py         > outputs/logs/restrade.log
$PY eval/mixres_analysis.py           > outputs/logs/mixres.log
$PY eval/sched_analysis.py            > outputs/logs/sched.log

echo "tables : $(ls outputs/camera_tables | tr '\n' ' ')"
echo "figures: $(ls outputs/figs | tr '\n' ' ')"
echo "--- headline numbers (paper abstract)"
grep -E '^\\def\\(TOsurv|TOtested|TOnonzero|TOcells|TOcomp|EQnat|PXcost)\{' outputs/camera_numbers.tex
