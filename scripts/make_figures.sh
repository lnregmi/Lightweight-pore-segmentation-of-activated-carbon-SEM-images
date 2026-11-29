#!/usr/bin/env bash
# Builds the tables, analyses and figures from results/ (run after the training scripts).
#   bash scripts/make_figures.sh           (Windows: PY=.venv/Scripts/python.exe bash scripts/make_figures.sh)
# Image figures: python -m src.paper_figures && python -m src.failure_analysis
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTHONWARNINGS=ignore
$PY -m src.summarize_phase2
$PY -m src.summarize_phase3
$PY -m src.summarize_phase4
$PY -m src.summarize_phase5
$PY -m src.measurement_analysis
$PY -m src.multiscale_validation --reps 6
$PY -m src.phase10
$PY -m src.paper_tables
$PY -I analysis/new_analyses.py . analysis/new_analyses.json
$PY -I analysis/arch_profile.py . analysis/arch_profile.json
$PY -I analysis/math_checks.py  . analysis/math_checks.json
mkdir -p figures
$PY analysis/cms_figures.py . analysis figures
$PY analysis/graphical_abstract.py . figures
echo "figures in figures/ and results/figures/, tables in results/tables/"
