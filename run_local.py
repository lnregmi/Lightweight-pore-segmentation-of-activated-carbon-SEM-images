"""All revision experiments on a computer with an NVIDIA GPU (Windows or Linux), from AC_colab.zip.

Setup (once), in the folder where AC_colab.zip was unzipped:
    python -m venv .venv
    Windows:  .venv\\Scripts\\activate        Linux:  source .venv/bin/activate
    install the CUDA build of PyTorch with the command which https://pytorch.org/get-started/locally/ shows
    pip install -r requirements.txt gdown
Run:
    python run_local.py            (add --int8 to rebuild the INT8 model and time it as well)

Steps (finished runs are skipped, so the script can be restarted after an interruption):
  1. dataset of Pokharel et al. (2024) from Google Drive (or dataset.zip placed next to this file)
  2. TinyNetD-FPN checkpoints of seed 0 (5 runs, results/rebuilt_baseline) and their masks
  3. elastic and grid distortion, cv5, seeds 0-2 (15 runs)
  4. leave one file-name group out (4 runs); random versus grouped split (10 runs)
  5. morphology, example figure, workflow time on one CPU thread, statistics, figures
  6. results/revision_results.zip -> send this file
About 35 runs: ~3.5 h on an RTX 4070 Laptop GPU. Keep the computer plugged in and awake.
"""

import argparse
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "sem-activated-carbon-dataset" / "sem-activated-carbon-dataset"
LOG = ROOT / "results" / "logs" / "run_local.log"
DATASET_ID = "1arcACo6jnXPurgLeVfFkm-jsyvkHhhZK"


def run(*args):
    cmd = [sys.executable, *args]
    print(f"\n>>> {' '.join(args)}  ({time.strftime('%H:%M')})", flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(f"\n>>> {' '.join(args)}\n")
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**__import__("os").environ, "PYTHONWARNINGS": "ignore", "PYTHONUNBUFFERED": "1"})
        for line in p.stdout:
            log.write(line)
            w = line.split()
            if not (w and w[0] == "epoch") or w[1] in ("50", "100"):
                print(line, end="", flush=True)
        if p.wait():
            sys.exit(f"failed: {' '.join(args)} (see {LOG})")


def dataset():
    if (DATA / "images").exists():
        return
    raw = ROOT / "dataset_raw"
    zp = ROOT / "dataset.zip"
    if not zp.exists():
        print("downloading the dataset from Google Drive ...", flush=True)
        subprocess.run([sys.executable, "-m", "gdown", f"https://drive.google.com/uc?id={DATASET_ID}", "-O", str(zp)],
                       check=True)
    zipfile.ZipFile(zp).extractall(raw)
    imgs = next(p for p in raw.rglob("images") if p.is_dir() and any(p.glob("img_*.tif")))
    DATA.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "masks"):
        shutil.copytree(imgs.parent / sub, DATA / sub)


def package():
    r = ROOT / "results"
    files = [r / n for n in ("augmentation_test.json", "generalization.json", "morphology.json", "workflow_timing.json",
                             "workflow_timing_int8.json", "measurement_analysis.json", "phase10.json")]
    files += sorted((r / "figures").glob("*.pdf"))
    for pattern in ("aug_geometric/TinyNetD-FPN/*.json", "ours/*/loso-f*_seed0.json", "ours/*/cv5_random-f*_seed0.json",
                    "rebuilt_baseline/TinyNetD-FPN/*.json", "logs/run_local.log"):
        files += sorted(r.glob(pattern))
    out = r / "revision_results.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.exists():
                z.write(f, f.relative_to(ROOT).as_posix())
    print(f"\n{out}: {sum(f.exists() for f in files)} files. Send this file.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--int8", action="store_true", help="rebuild the INT8 model and time the INT8 workflow")
    args = ap.parse_args()
    import torch
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU: install the CUDA build of PyTorch (see the top of this file)")
    print("GPU:", torch.cuda.get_device_name(0))

    dataset()
    run("-c", "from src.data import list_samples; n = len(list_samples()); print(n, 'images'); assert n == 127")

    # 2. seed-0 checkpoints and masks (separate results folder: the results of the article stay unchanged)
    run("-m", "src.train", "--models", "TinyNetD-FPN", "--split", "cv5", "--folds", "0", "1", "2", "3", "4",
        "--seeds", "0", "--save-checkpoint", "--results-dir", "results/rebuilt_baseline")
    if not (ROOT / "results/phase4/pred/TinyNetD-FPN/cv5-f4/test").exists():
        run("-c", "from src.predict_probs import predict_network; predict_network('TinyNetD-FPN')")

    # 3. elastic and grid distortion
    run("-m", "src.train", "--models", "TinyNetD-FPN", "--split", "cv5", "--folds", "0", "1", "2", "3", "4",
        "--seeds", "0", "1", "2", "--geometric", "elastic_grid", "--results-dir", "results/aug_geometric")
    run("-m", "src.augmentation_test")

    # 4. generalization and leakage
    run("-m", "src.train", "--models", "TinyNetD-FPN", "--split", "loso", "--folds", "0", "1", "2", "3", "--seeds", "0")
    run("-m", "src.train", "--models", "TinyNetD-FPN", "FPN-R50", "--split", "cv5_random",
        "--folds", "0", "1", "2", "3", "4", "--seeds", "0")
    run("-m", "src.generalization")

    # 5. analyses
    run("-m", "src.morphology")
    run("-m", "src.example_figure")
    run("-m", "src.workflow_timing")
    if args.int8:
        keep = ROOT / "results" / "deploy_int8.json"
        backup = keep.read_bytes() if keep.exists() else None
        run("-m", "src.deploy_int8", "--models", "TinyNetD-FPN", "--skip-timing")
        if backup is not None:
            keep.write_bytes(backup)          # the INT8 results of the article stay unchanged
        run("-m", "src.workflow_timing", "--int8")
    run("-m", "src.measurement_analysis")
    run("-m", "src.phase10")
    package()


if __name__ == "__main__":
    main()
