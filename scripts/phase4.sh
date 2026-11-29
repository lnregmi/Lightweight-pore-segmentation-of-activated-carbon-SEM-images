#!/usr/bin/env bash
# Phase 4, the whole pipeline in order (about 1.5 h; the GPU only for the network predictions, the
# random-forest refit is the slowest step). Each step reads the previous one's output; steps 2-4 take
# --models to redo single models and keep the others' results.
# Usage, from the project root:  bash scripts/phase4.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
# one-thread CPU times of every model: median of 3 passes pinned to the fastest core
$PY -W ignore -m src.retime_models --passes 3
# INT8 build and pinned timing of the native tiny model
$PY -W ignore -m src.deploy_int8 --models TinyNetD-FPN
$PY -W ignore -m src.predict_probs     # masks + probabilities, validation and test, every model
$PY -W ignore -m src.phase4_filter     # steps 1-2
$PY -W ignore -m src.phase4_metrology  # steps 3-5
$PY -W ignore -m src.summarize_phase4
