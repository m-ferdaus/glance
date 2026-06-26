#!/usr/bin/env bash
# Build the paper PDF. Requires a LaTeX distribution (e.g. TinyTeX/TeXLive) on PATH.
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode main.tex > /dev/null
bibtex main > /dev/null
pdflatex -interaction=nonstopmode main.tex > /dev/null
pdflatex -interaction=nonstopmode main.tex | grep -E "Output written|Undefined" || true
echo "built main.pdf"
