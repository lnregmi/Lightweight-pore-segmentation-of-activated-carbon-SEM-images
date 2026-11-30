"""Representative segmentations: the test images of TinyNetD-FPN at the 90th, 50th and 10th percentile
of Dice (success, moderate, failure), with the SEM image, the label mask and the comparison
(true positive, false positive, false negative pixels).

Needs the dataset and the Phase 4 masks.  Usage:  python -m src.example_figure
Writes results/figures/examples.{png,pdf}.
"""

import json

import numpy as np

from src.data import PROJECT_ROOT, load_image, load_mask, pixel_sizes, samples_by_name
from src.morphology import predicted_mask
from src.phase4_filter import OUT_JSON as FILTER_JSON
from src.splits import load_fold

RES = PROJECT_ROOT / "results"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.summarize_phase4 import DOUBLE_IN, elsevier_style
    elsevier_style()
    per = {}
    for f in range(5):
        base = RES / "rebuilt_baseline" if (RES / "rebuilt_baseline").exists() else RES / "ours"   # same run as the masks
        for p in json.load(open(base / "TinyNetD-FPN" / f"cv5-f{f}_seed0.json"))["per_image"]:
            per[p["name"]] = (p["dice"], f)
    names = sorted(per, key=lambda n: per[n][0])
    picks = [names[int(q * (len(names) - 1))] for q in (0.9, 0.5, 0.1)]
    choices = json.load(open(FILTER_JSON))["models"]["TinyNetD-FPN"]["choices"]
    nm_of = pixel_sizes()
    fig, axes = plt.subplots(3, 3, figsize=(DOUBLE_IN, DOUBLE_IN * 0.72), layout="constrained")
    for row, (n, title) in enumerate(zip(picks, ("Success", "Moderate", "Failure"))):
        s = samples_by_name([n])[0]
        img, gt = load_image(s["image"]), load_mask(s["mask"])
        pred = predicted_mask(n, per[n][1], choices, nm_of[n])
        dice = 2 * (gt & pred).sum() / max(gt.sum() + pred.sum(), 1)   # of the mask shown
        cmp_ = np.zeros(gt.shape + (3,))
        cmp_[gt & pred] = (0.0, 0.45, 0.70)     # true positive, blue
        cmp_[~gt & pred] = (0.84, 0.37, 0.0)    # false positive, vermillion
        cmp_[gt & ~pred] = (0.94, 0.89, 0.26)   # false negative, yellow
        for col, (im, lab) in enumerate(((img, "SEM image"), (gt, "Label mask"), (cmp_, "Comparison"))):
            ax = axes[row, col]
            ax.imshow(im, cmap="gray" if col < 2 else None, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"{title}\n{n}, Dice {100 * dice:.1f} %", fontsize=7)
            if row == 2:
                ax.set_xlabel(f"({'abc'[col]}) {lab}", fontsize=7.5)
    for sp in axes.ravel():
        for side in sp.spines.values():
            side.set_linewidth(0.4)
    fig.savefig(RES / "figures" / "examples.pdf"); fig.savefig(RES / "figures" / "examples.png", dpi=400)
    print(picks)


if __name__ == "__main__":
    main()
