"""Pack the files which the Colab notebook needs into AC_colab.zip (run on the computer with the results).

Code, splits, metadata, the dataset, the TinyNetD-FPN checkpoints and INT8 models of cv5 seed 0, the
per-image results of TinyNetD-FPN and FPN-R50, the Phase 4 masks of TinyNetD-FPN and the result files
of the top level of results/. Upload AC_colab.zip to the folder AC_revision of your Google Drive.

Usage:  python -m src.pack_for_colab
"""

import zipfile
from pathlib import Path

from src.data import DATA_DIR, PROJECT_ROOT

R = PROJECT_ROOT


def files():
    for pattern in ("src/*.py", "scripts/*.sh", "analysis/*.py", "splits/*.json", "data/*.csv",
                    "requirements.txt", "results/*.json", "results/*.csv",
                    "results/ours/TinyNetD-FPN/*.json", "results/ours/FPN-R50/*.json",
                    "checkpoints/TinyNetD-FPN/cv5-f*_seed0.pt", "checkpoints/onnx/TinyNetD-FPN_cv5-f*_seed0*.onnx"):
        yield from R.glob(pattern)
    yield from (R / "results" / "phase4" / "pred" / "TinyNetD-FPN").rglob("*.png")
    for sub in ("images", "masks"):
        yield from (DATA_DIR / sub).glob("*.tif")


def main():
    out = R / "AC_colab.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(set(files())):
            z.write(f, f.relative_to(R).as_posix())
            n += 1
    print(f"{out}: {n} files, {out.stat().st_size / 2**20:.0f} MB -> upload to Google Drive/AC_revision/")


if __name__ == "__main__":
    main()
