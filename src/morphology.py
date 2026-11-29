"""Pore morphology of the label masks and of the TinyNetD-FPN masks, by file-name group.

Per pore instance (resolvability floor, split at neck 0.5, pores touching the image border excluded):
equivalent diameter [nm], perimeter [nm], circularity 4 pi A / P^2, aspect ratio (major / minor axis
of the inertia ellipse) and solidity (area / convex-hull area). Pores below 10 px of equivalent
diameter are excluded, since perimeter and solidity are not defined reliably on a few pixels.
Group comparison on unit medians (one value per zoom-series unit), Kruskal-Wallis test.

Needs the dataset (data/images, data/masks) and the Phase 4 masks (python -m src.predict_probs).
Writes results/morphology.json and results/figures/morphology.{png,pdf}.
Usage:  python -m src.morphology
"""

import json
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy import stats
from skimage.measure import regionprops

from src.data import PROJECT_ROOT, list_samples, load_mask, pixel_sizes
from src.phase4_filter import OUT_JSON as FILTER_JSON
from src.phase4_filter import apply_filter
from src.pores import keep_components, split_pores
from src.predict_probs import folder
from src.splits import load_fold

OUT = PROJECT_ROOT / "results" / "morphology.json"
GROUPS = json.load(open(PROJECT_ROOT / "splits" / "groups.json"))
MIN_D_PX = 10
KEYS = ("d_nm", "perimeter_nm", "circularity", "aspect_ratio", "solidity")


def descriptors(mask, nm):
    inst, n = split_pores(keep_components(mask, nm))
    h, w = mask.shape
    out = []
    for r in regionprops(inst):
        y0, x0, y1, x1 = r.bbox
        if y0 == 0 or x0 == 0 or y1 == h or x1 == w:
            continue
        d = 2 * np.sqrt(r.area / np.pi)
        if d < MIN_D_PX or r.perimeter <= 0:
            continue
        out.append({"d_nm": d * nm, "perimeter_nm": r.perimeter * nm,
                    "circularity": min(4 * np.pi * r.area / r.perimeter ** 2, 1.0),
                    "aspect_ratio": r.axis_major_length / max(r.axis_minor_length, 1e-9), "solidity": r.solidity})
    return out


def predicted_mask(name, fold, choices, nm, model="TinyNetD-FPN"):
    p = folder(model, fold, "test") / f"{name}.png"
    mask = np.asarray(Image.open(p)) > 0
    prob = np.asarray(Image.open(p.with_name(p.stem + "_p.png"))) / 256.0
    return apply_filter(mask, prob, nm, *choices[fold]["any"])


def main():
    nm_of = pixel_sizes()
    choices = json.load(open(FILTER_JSON))["models"]["TinyNetD-FPN"]["choices"]
    fold_of = {n: f for f in range(5) for n in load_fold("cv5", f)["test"]}
    pores = {"label": defaultdict(list), "pred": defaultdict(list)}
    for s in list_samples():
        n, nm = s["name"], nm_of[s["name"]]
        pores["label"][n] = descriptors(load_mask(s["mask"]), nm)
        pores["pred"][n] = descriptors(predicted_mask(n, fold_of[n], choices, nm), nm)
    series = {s["name"]: s["series"] for s in list_samples()}
    res = {}
    for src_ in ("label", "pred"):
        by_group = {}
        for g in sorted(set(series.values())):
            names = [n for n in series if series[n] == g]
            units = defaultdict(list)
            for n in names:
                units[GROUPS[n]].extend(pores[src_][n])
            unit_med = {k: [float(np.median([p[k] for p in v])) for v in units.values() if v] for k in KEYS}
            allp = [p for n in names for p in pores[src_][n]]
            by_group[g] = {"pores": len(allp),
                           "median": {k: float(np.median([p[k] for p in allp])) if allp else None for k in KEYS},
                           "iqr": {k: [float(x) for x in np.percentile([p[k] for p in allp], [25, 75])] if allp else None for k in KEYS},
                           "unit_medians": unit_med}
        tests = {k: dict(zip(("H", "p"), map(float, stats.kruskal(*[by_group[g]["unit_medians"][k] for g in by_group
                                                                 if len(by_group[g]["unit_medians"][k]) > 1]))))
                 for k in KEYS}
        res[src_] = {"groups": by_group, "kruskal": tests}
    # agreement of predicted and labelled group medians
    res["agreement"] = {k: {g: [res["label"]["groups"][g]["median"][k], res["pred"]["groups"][g]["median"][k]]
                            for g in res["label"]["groups"]} for k in KEYS}
    json.dump(res, open(OUT, "w"), indent=1)
    figure(res)
    for k in KEYS:
        print(k, {g: [round(v, 3) for v in res["agreement"][k][g]] for g in res["agreement"][k]},
              "KW p label", round(res["label"]["kruskal"][k]["p"], 4))


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.summarize_phase4 import BLUE, DOUBLE_IN, elsevier_style
    elsevier_style()
    groups = list(res["label"]["groups"])
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE_IN, 2.0), layout="constrained")
    for ax, k, lab in zip(axes, ("d_nm", "circularity", "aspect_ratio", "solidity"),
                          ("Equivalent diameter [nm]", "Circularity [–]", "Aspect ratio [–]", "Solidity [–]")):
        data = [res["label"]["groups"][g]["unit_medians"][k] for g in groups]
        ax.boxplot(data, widths=0.55, showfliers=False, medianprops={"color": BLUE})
        for i, d in enumerate(data):
            ax.plot(np.full(len(d), i + 1) + np.linspace(-0.12, 0.12, len(d)), d, "o", color="0.35", markersize=2)
        pred = [res["pred"]["groups"][g]["median"][k] for g in groups]
        ax.plot(np.arange(1, len(groups) + 1), pred, "D", color="#D55E00", markersize=3.5, label="TinyNetD-FPN")
        ax.set_xticks(np.arange(1, len(groups) + 1), [g if g != "plain" else "U" for g in groups])
        ax.set_ylabel(lab)
        if k == "d_nm":
            ax.set_yscale("log")
        ax.set_title(f"Kruskal–Wallis p = {res['label']['kruskal'][k]['p']:.2g}", fontsize=6.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=6, loc="lower left")
    d = PROJECT_ROOT / "results" / "figures"
    fig.savefig(d / "morphology.pdf"); fig.savefig(d / "morphology.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
