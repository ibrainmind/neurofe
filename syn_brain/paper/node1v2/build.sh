#!/bin/bash
# Build report.pdf. Figures must exist first:
#   PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.node1v2_study     # experiments -> npz
#   PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.node1v2_figures   # npz -> figs/*.pdf
set -e
cd "$(dirname "$0")"
latexmk -pdf -quiet -interaction=nonstopmode report.tex
latexmk -c >/dev/null 2>&1 || true      # drop aux files, keep the pdf
echo "built: $(pwd)/report.pdf"
