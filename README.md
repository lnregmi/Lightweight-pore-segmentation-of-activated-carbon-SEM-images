# Lightweight pore segmentation of activated carbon SEM images

Code for the article "Lightweight deep learning for multiscale pore characterization of activated carbon
from scanning electron microscope images".

## Setup

Python 3.13. Install PyTorch for your platform (https://pytorch.org), then:

```bash
pip install -r requirements.txt
```

## Data

Download the SEM images and masks of the dataset paper [1] from
https://github.com/bhimrazy/sem-segmentation and place them in:

```
sem-activated-carbon-dataset/sem-activated-carbon-dataset/
```

`data/metadata.csv` (pixel sizes) and `splits/` are included: `groups.json` (zoom-series units),
`cv5.json` (5-fold cross-validation, zoom series kept in one fold), `cv5_random.json` (the same scheme
with zoom series split, for the leakage), `loso.json` (leave one file-name group out) and
`paper_seed42.json` (split of the dataset paper).

## Reproduce

Run the scripts in order (GPU recommended); each step uses the outputs of the previous one.
After steps 1-5, `bash scripts/run_revision.sh` runs all remaining experiments (steps 6 and 6b) and the
analyses in one go and writes `results/revision_results.zip`.

| Step | Command | Output |
|---|---|---|
| 1 | `bash scripts/phase1.sh` then `bash scripts/phase1_followup.sh` | Benchmark networks and classical methods |
| 2 | `bash scripts/phase2.sh` | All networks, accuracy and CPU cost |
| 3 | `bash scripts/phase3.sh` | Pixel-size input, FiLM, distillation, INT8 |
| 4 | `bash scripts/phase4.sh` | CPU times, INT8 model, porosity, pore sizes and pore classes |
| 5 | `bash scripts/phase5.sh` | Learning curves |
| 6 | `bash scripts/phase11.sh` | Leave-one-group-out, random vs grouped split, workflow time, morphology, examples |
| 6b | `bash scripts/phase12.sh` | Optional: elastic and grid distortion for TinyNetD-FPN |
| 7 | `bash scripts/make_figures.sh` | Tables, statistics, synthetic validation and figures |
| 8 | `python -m src.paper_figures` and `python -m src.failure_analysis` | Image figures |

Scripts for the analyses of the article:

| Script | Content |
|---|---|
| `src/phase10.py` | Multiscale pore-size estimator (Eq. 6) on zoom series and material classes |
| `src/multiscale_validation.py` | Synthetic microstructures with known pore-size distribution (CPU only, ~1 h) |
| `src/measurement_analysis.py` | Group-aware conformal intervals, clustered Bland–Altman, bootstrap intervals, detectability, three seeds |
| `src/generalization.py` | Leakage and leave-one-group-out summary |
| `src/morphology.py` | Circularity, aspect ratio, solidity and perimeter by group |
| `src/workflow_timing.py` | CPU time and peak memory of the complete workflow |

Results are written to `results/`, figures to `figures/` and `results/figures/`. On Windows, prefix
each script with `PY=.venv/Scripts/python.exe`. CPU times depend on the processor.

## Environment of the article

Seeds 0, 1 and 2 (`--seeds`). Training: NVIDIA RTX 4070 Laptop GPU (8 GB). CPU times: one thread pinned
to a performance core of an Intel Core Ultra 9 185H. Python 3.13, PyTorch 2.12, segmentation-models-pytorch
0.6.0, ONNX Runtime 1.26 (versions in `requirements.txt`).

## Citation

See `CITATION.cff` for this code. The dataset paper:

[1] B. Pokharel, D. S. Pandey, A. Sapkota, B. Yadav, V. Gurung, M. P. Adhikari, L. N. Regmi and
N. B. Adhikari, "A comparative study of state-of-the-art deep learning models for semantic segmentation
of pores in scanning electron microscope images of activated carbon," *IEEE Access*, vol. 12,
pp. 50217–50243, 2024, doi: 10.1109/ACCESS.2024.3381523.

```bibtex
@article{pokharel2024,
  author  = {Pokharel, Bishwas and Pandey, Deep Shankar and Sapkota, Anjuli and Yadav, Bhimraj and
             Gurung, Vasanta and Adhikari, Mandira Pradhananga and Regmi, Lok Nath and Adhikari, Nanda Bikram},
  title   = {A Comparative Study of State-of-the-Art Deep Learning Models for Semantic Segmentation of
             Pores in Scanning Electron Microscope Images of Activated Carbon},
  journal = {IEEE Access},
  volume  = {12},
  pages   = {50217--50243},
  year    = {2024},
  doi     = {10.1109/ACCESS.2024.3381523}
}
```

## License

MIT
