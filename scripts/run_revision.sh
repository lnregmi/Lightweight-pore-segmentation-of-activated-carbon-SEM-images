#!/usr/bin/env bash
# All GPU experiments of the revision in one run (about 3.5 h on an RTX 4070 Laptop GPU), then the
# analyses and figures, then results/revision_results.zip with everything the article needs.
#
#   bash scripts/run_revision.sh
#   Windows (Git Bash):  PY=.venv/Scripts/python.exe bash scripts/run_revision.sh
#
# Resumable: finished runs are skipped, so the script can be restarted after an interruption.
#   1. elastic and grid distortion, TinyNetD-FPN, cv5, seeds 0-2       15 runs  ~1.5 h
#   2. leave one file-name group out, TinyNetD-FPN                       4 runs  ~0.3 h
#   3. random 5-fold split, TinyNetD-FPN and FPN-R50                    10 runs  ~1.5 h
#   4. workflow time (FP32, INT8), morphology, example figure (CPU)               ~0.2 h
#   5. statistics and figures (CPU)                                               ~0.1 h
set -eo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
mkdir -p results/logs
LOG=results/logs/run_revision.log
step() { echo; echo "=== $* ($(date '+%H:%M'))" | tee -a "$LOG"; }
run() { "$PY" "$@" 2>&1 | tee -a "$LOG"; }

step "0 preflight"
run -m src.preflight

step "1 elastic and grid distortion"
run -m src.train --models TinyNetD-FPN --split cv5 --folds 0 1 2 3 4 --seeds 0 1 2 \
    --geometric elastic_grid --results-dir results/aug_geometric
run -m src.augmentation_test

step "2 leave one file-name group out"
run -m src.train --models TinyNetD-FPN --split loso --folds 0 1 2 3 --seeds 0

step "3 random versus grouped split"
run -m src.train --models TinyNetD-FPN FPN-R50 --split cv5_random --folds 0 1 2 3 4 --seeds 0
run -m src.generalization

step "4 workflow time, morphology, examples"
run -m src.workflow_timing
run -m src.workflow_timing --int8
run -m src.morphology
run -m src.example_figure

step "5 statistics and figures"
run -m src.measurement_analysis
run -m src.phase10

step "6 package"
"$PY" - <<'EOF'
import zipfile, pathlib
r = pathlib.Path("results")
files = [r / f for f in ("augmentation_test.json", "generalization.json", "workflow_timing.json",
                         "workflow_timing_int8.json", "morphology.json", "measurement_analysis.json",
                         "phase10.json", "logs/run_revision.log")]
files += sorted((r / "figures").glob("*.pdf"))
files += sorted(r.glob("aug_geometric/TinyNetD-FPN/*.json")) + sorted(r.glob("ours/*/loso-f*_seed0.json"))
files += sorted(r.glob("ours/*/cv5_random-f*_seed0.json"))
with zipfile.ZipFile(r / "revision_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if f.exists():
            z.write(f)
print(f"results/revision_results.zip: {sum(f.exists() for f in files)} files")
EOF
echo "Done. Send results/revision_results.zip."
