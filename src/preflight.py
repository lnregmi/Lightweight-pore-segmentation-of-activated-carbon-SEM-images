"""Checks before scripts/run_revision.sh: GPU, dataset, checkpoints, INT8 models and Phase 4 masks.
Usage:  python -m src.preflight"""

import sys

import torch

from src.data import DATA_DIR, list_samples
from src.deploy_int8 import ONNX_DIR
from src.predict_probs import folder
from src.splits import load_fold
from src.train import CHECKPOINT_DIR

ok = True


def check(cond, msg, hint=""):
    global ok
    print(("  ok    " if cond else "  MISS  ") + msg + ("" if cond else f"  -> {hint}"))
    ok &= bool(cond)


print("Preflight")
check(torch.cuda.is_available(), "CUDA GPU" + (f": {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""),
      "install the CUDA build of PyTorch")
try:
    n = len(list_samples())
except Exception as e:  # noqa: BLE001
    n = 0
    print("   ", e)
check(n == 127, f"dataset: {n} unique images in {DATA_DIR}", "place the dataset as described in README.md")
check(all((CHECKPOINT_DIR / "TinyNetD-FPN" / f"cv5-f{f}_seed0.pt").exists() for f in range(5)),
      "TinyNetD-FPN checkpoints cv5 seed 0", "run scripts/phase2.sh (saves the checkpoints)")
check(all((ONNX_DIR / f"TinyNetD-FPN_cv5-f{f}_seed0.int8.onnx").exists() for f in range(5)),
      "TinyNetD-FPN INT8 models", "run scripts/phase4.sh")
test0 = load_fold("cv5", 0)["test"]
check(all((folder("TinyNetD-FPN", 0, "test") / f"{x}.png").exists() for x in test0),
      "Phase 4 masks of TinyNetD-FPN", "run scripts/phase4.sh")
sys.exit(0 if ok else 1)
