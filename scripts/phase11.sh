#!/usr/bin/env bash
# Optional experiments, not reported in the article (leave-one-group-out of TinyNetD-FPN, random split, workflow time, morphology).
# Needs the dataset, the cv5 checkpoints of Phase 2 and the Phase 4 masks.
set -eo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p results/logs
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
LOG=results/logs/phase11.log
run() { "$PY" "$@" 2>&1 | tee -a "$LOG"; }

# 1. leave one file-name group (precursor) out, TinyNetD-FPN (FPN-R50 ran in Phase 1)
run -m src.train --models TinyNetD-FPN --split loso --folds 0 1 2 3 --seeds 0
# 2. random 5-fold split with the same recipe and seed
run -m src.train --models TinyNetD-FPN FPN-R50 --split cv5_random --folds 0 1 2 3 4 --seeds 0
run -m src.generalization
# 3. complete workflow on one CPU thread, FP32 and INT8
run -m src.workflow_timing
run -m src.workflow_timing --int8
# 4. pore morphology by group and representative segmentations
run -m src.morphology
run -m src.example_figure
