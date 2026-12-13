#!/bin/bash
# Build report.pdf for the problem-formulation discussion document.
# Figures first (tabulated numbers only, no results files needed):
#   PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.problem_formulation_figures
# scale.pdf and localization.pdf are copies of paper/node1v2/figs/fig8_scale.pdf and
# fig9_localization.pdf (regenerate those with scripts/node1v2_figures.py if results change).
set -e
cd "$(dirname "$0")"
if command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -quiet -interaction=nonstopmode report.tex
  latexmk -c >/dev/null 2>&1 || true
elif command -v tectonic >/dev/null 2>&1; then
  tectonic report.tex
else
  echo "no LaTeX engine found (need latexmk+pdflatex, or tectonic)" >&2; exit 1
fi
echo "built: $(pwd)/report.pdf"
