#!/usr/bin/env bash
# Runs the whole pipeline in order and records how long each step takes.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf out                      # fresh simulated stream, lake and checkpoint every run
mkdir -p results
echo "step,seconds" > results/runtimes.csv
for step in 01_make_stream 02_stream 03_olap 04_figures; do
  echo "=== $step ==="
  start=$(date +%s)
  uv run python src/$step.py
  echo "$step,$(( $(date +%s) - start ))" >> results/runtimes.csv
done
cat results/runtimes.csv
