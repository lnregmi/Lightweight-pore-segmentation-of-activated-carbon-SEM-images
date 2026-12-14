# Lightweight pore segmentation of activated carbon SEM images

Code for the article "Lightweight deep learning for multiscale pore characterization of activated carbon
from scanning electron microscope images".

## Main results

Five-fold cross-validation on 127 SEM images of activated carbon from four precursors, with every zoom
series in one fold, against 30 networks and four classical methods.

| Measure | TinyNetD-FPN | FPN-R50 |
|---|---|---|
| Parameters | 0.95 M | 26 M |
| Dice | 66.0 | 66.7 |
| Pore F1 | 51.2 | 56.8 |
| CPU time per image, one thread | 248 ms (INT8: 139 ms) | 2,818 ms |

- TinyNetD-FPN exceeds the four networks of the published benchmark [1] by 5.5 to 9.3 Dice points
  (Holm-corrected p ≤ 0.011).
- 14 of the 25 test images of the published split have an image of the same zoom series in the training
  set; this leakage raises the Dice of these images by 9.1 points.
- On synthetic zoom series, the multiscale estimator recovers the areal pore fraction with a mean error of
  −1.2 % (single images: 27 %).
- The group-aware conformal intervals of the pore fraction reach a coverage of 94.5 %.

## Article structure and code

The article consists of a main paper and a supplementary material (Sections S1–S7).

| Article | Content | Code |
|---|---|---|
| Sec. 2.1, Table 2 | SEM images, pixel sizes, zoom series | `src/metadata.py`, `src/splits.py`, `data/`, `splits/` |
| Sec. 2.2–2.3, Fig. 2, Table 3 | TinyNetD-FPN | `src/tiny_models.py`, `src/models.py` |
| Sec. 2.4 | Training | `src/train.py`, `src/data.py` |
| Sec. 2.5 | Pore separation, local thickness, IUPAC classes | `src/pores.py`, `src/pore_filter.py`, `src/phase4_metrology.py` |
| Sec. 2.6 | Multiscale pore-size estimator | `src/phase10.py` |
| Sec. 2.7 | Group-aware conformal intervals | `src/measurement_analysis.py` |
| Sec. 2.8 | Benchmark networks, published protocol, classical methods | `src/reproduce_paper.py`, `src/classical.py` |
| Sec. 2.10 | CPU time, FLOPs, INT8 deployment | `src/profile_models.py`, `src/retime_models.py`, `src/deploy_int8.py`, `analysis/arch_profile.py` |
| Sec. 3.1, Table 4 | Accuracy against the benchmark networks | `src/paper_tables.py`, `analysis/new_analyses.py` |
| Sec. 3.2, Figs. 3–4, Table 5 | Accuracy and computational cost | `analysis/cms_figures.py`, `analysis/math_checks.py` |
| Sec. 3.3, Fig. 5, Table 6 | Pore fraction, pore-size distribution, pore classes | `src/summarize_phase4.py`, `analysis/cms_figures.py` |
| Sec. 3.4, Fig. 6 | Pore detectability | `src/measurement_analysis.py` |
| Sec. 3.5, Figs. 7–9 | Synthetic validation, multiscale distributions, conformal intervals | `src/multiscale_validation.py`, `src/phase10.py` |
| Sec. 3.6, Table 7 | Precursor groups | `src/phase10.py` |
| Sec. 3.7, Fig. 10 | Leave-one-group-out, learning curves | `src/learning_curve.py`, `src/summarize_phase5.py` |
| S1 | Published protocol against cross-validation, leakage | `src/reproduce_paper.py`, `src/paper_figures.py`, `analysis/cms_figures.py` |
| S2 | SEM images and label masks | `src/paper_figures.py` |
| S3 | Compared configurations | `src/paper_tables.py` |
| S4–S5 | Six indicators, robustness across magnifications | `analysis/new_analyses.py`, `analysis/cms_figures.py` |
| S6 | SEM metadata, distillation, quantization | `src/summarize_phase3.py`, `src/deploy_int8.py` |
| S7 | Failure cases | `src/failure_analysis.py` |

The graphical abstract is made by `analysis/graphical_abstract.py`.

## Setup

Python 3.13. Install PyTorch for your platform (https://pytorch.org), then:

```bash
pip install -r requirements.txt
```

## Data

Download the SEM images and masks of the dataset paper [1] from
https://github.com/sem-segmentation/sem-segmentation and place them in:

```
sem-activated-carbon-dataset/sem-activated-carbon-dataset/
```

`data/metadata.csv` (pixel sizes) and `splits/` are included: `groups.json` (zoom-series units),
`cv5.json` (5-fold cross-validation, zoom series kept in one fold), `cv5_random.json` (the same scheme
with zoom series split), `loso.json` (leave one file-name group out) and `paper_seed42.json` (split of
the dataset paper).

## Reproduce

Run the scripts in order (GPU recommended); each step uses the outputs of the previous one.

| Step | Command | Output |
|---|---|---|
| 1 | `bash scripts/phase1.sh` then `bash scripts/phase1_followup.sh` | Benchmark networks, published protocol, classical methods, leave-one-group-out of FPN-R50 |
| 2 | `bash scripts/phase2.sh` | All networks, accuracy and CPU cost |
| 3 | `bash scripts/phase3.sh` | Pixel-size input, FiLM, distillation, INT8 |
| 4 | `bash scripts/phase4.sh` | CPU times, INT8 model, pore fraction, pore sizes and pore classes |
| 5 | `bash scripts/phase5.sh` | Learning curves |
| 6 | `bash scripts/make_figures.sh` | Tables, statistics, synthetic validation, multiscale estimator, conformal intervals, figures |
| 7 | `python -m src.paper_figures` and `python -m src.failure_analysis` | Image figures of the supplementary material |

Optional experiments, not reported in the article: `bash scripts/phase11.sh` (leave-one-group-out of
TinyNetD-FPN, random against grouped split, workflow time, morphology) and `bash scripts/phase12.sh`
(elastic and grid distortion). `bash scripts/run_revision.sh` runs both and the analyses in one go.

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
