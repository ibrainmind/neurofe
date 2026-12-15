#!/bin/bash
# Build report.pdf for the direction-map (BFS of next-step options) document. No figures.
set -e
cd "$(dirname "$0")"
export PATH="$PATH:$HOME/.TinyTeX/bin/x86_64-linux"
pdflatex -interaction=nonstopmode report.tex >/dev/null
pdflatex -interaction=nonstopmode report.tex | grep -E "Output written" || true
rm -f report.aux report.log report.out
echo "built: $(pwd)/report.pdf"
