#!/usr/bin/env bash
# Elastic and grid distortion for TinyNetD-FPN: cv5, seeds 0-2, same recipe as the baseline.
# About 15 runs (~6 min each on an RTX 4070 Laptop GPU). Results in results/aug_geometric/ (baseline untouched).
set -eo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p results/logs
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
"$PY" -m src.train --models TinyNetD-FPN --split cv5 --folds 0 1 2 3 4 --seeds 0 1 2 \
    --geometric elastic_grid --results-dir results/aug_geometric 2>&1 | tee -a results/logs/phase12.log
"$PY" -m src.augmentation_test 2>&1 | tee -a results/logs/phase12.log
