#!/usr/bin/env bash
set -euo pipefail
report_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$report_dir"
mkdir -p build
for pass in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex > "build/compile-pass${pass}.txt" 2>&1
done
cp build/main.pdf main.pdf
printf 'Compiled report: %s/main.pdf\n' "$report_dir"
