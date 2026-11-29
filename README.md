# Lightweight pore segmentation of activated carbon SEM images

Code for the article "Lightweight deep learning for pore characterization of activated carbon from
scanning electron microscope images".

## Setup

Python 3.13. Install PyTorch for your platform (https://pytorch.org), then:

```bash
pip install -r requirements.txt
```

## Data

Download the SEM images and masks of Pokharel et al. (IEEE Access 12, 2024, 50217–50243) from
https://github.com/bhimrazy/sem-segmentation and place them in:

```
sem-activated-carbon-dataset/sem-activated-carbon-dataset/
```

`data/metadata.csv` (pixel sizes) and `splits/` (5-fold cross-validation, zoom series kept in one fold)
are included.

## Reproduce

Run the scripts in order (GPU recommended); each step uses the outputs of the previous one.

| Step | Command | Output |
|---|---|---|
| 1 | `bash scripts/phase1.sh` then `bash scripts/phase1_followup.sh` | Benchmark networks and classical methods |
| 2 | `bash scripts/phase2.sh` | All networks, accuracy and CPU cost |
| 3 | `bash scripts/phase3.sh` | Pixel-size input, FiLM, distillation, INT8 |
| 4 | `bash scripts/phase4.sh` | Porosity, pore sizes and pore classes |
| 5 | `bash scripts/phase5.sh` | Learning curves |
| 6 | `bash scripts/make_figures.sh` | Tables, analyses and figures |
| 7 | `python -m src.paper_figures` and `python -m src.failure_analysis` | Image figures |

Results are written to `results/`, figures to `figures/` and `results/figures/`. On Windows, prefix
each script with `PY=.venv/Scripts/python.exe`. CPU times depend on the processor.

## Citation

See `CITATION.cff`. Please also cite the dataset paper (doi:10.1109/ACCESS.2024.3381523).

## License

MIT
