"""Effect of elastic and grid distortion (train.py --geometric elastic_grid) on TinyNetD-FPN.

Compares results/aug_geometric/TinyNetD-FPN with the baseline results/ours/TinyNetD-FPN on the same cv5
folds and seeds: Dice (per image, mean over the seeds present in both), pore F1, pore recall and the
pore-fraction error (resolvability floor as the only filter). Paired differences with 95 % cluster-bootstrap
intervals over the zoom-series units and a Wilcoxon signed-rank test on the unit means.
Decision rule (fixed before the runs): the augmentation is adopted only if the 95 % interval of the
Dice difference lies above zero and the pore F1 does not fall.

Usage:  python -m src.augmentation_test     (after scripts/phase12.sh)
Writes results/augmentation_test.json.
"""

import json
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from src.data import PROJECT_ROOT

RES = PROJECT_ROOT / "results"
GROUPS = json.load(open(PROJECT_ROOT / "splits" / "groups.json"))
MODEL = "TinyNetD-FPN"
DIRS = {"baseline": RES / "ours" / MODEL, "elastic_grid": RES / "aug_geometric" / MODEL}


def load(d, seed):
    out = {}
    for f in range(5):
        p = d / f"cv5-f{f}_seed{seed}.json"
        if not p.exists():
            return None
        for r in json.load(open(p))["per_image"]:
            out[r["name"]] = r
    return out


def boot(names, stat, b=2000, seed=0):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for n in names:
        by[GROUPS[n]].append(n)
    keys = sorted(by)
    d = [stat([n for i in rng.integers(0, len(keys), len(keys)) for n in by[keys[i]]]) for _ in range(b)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    seeds = [s for s in (0, 1, 2) if load(DIRS["baseline"], s) and load(DIRS["elastic_grid"], s)]
    if not seeds:
        raise SystemExit("no complete seed in results/aug_geometric; run scripts/phase12.sh")
    runs = {k: [load(d, s) for s in seeds] for k, d in DIRS.items()}
    names = sorted(runs["baseline"][0])
    dice = {k: {n: float(np.mean([r[n]["dice"] for r in v])) for n in names} for k, v in runs.items()}
    err = {k: {n: float(np.mean([abs(r[n]["porosity_pred"] - r[n]["porosity_gt"]) for r in v])) for n in names}
           for k, v in runs.items()}

    def f1(k, ns):
        return float(np.mean([200 * sum(r[n]["pores_matched"] for n in ns) /
                              max(sum(r[n]["pores_pred"] + r[n]["pores_gt"] for n in ns), 1) for r in runs[k]]))

    def recall(k, ns):
        return float(np.mean([100 * sum(r[n]["pores_matched"] for n in ns) / max(sum(r[n]["pores_gt"] for n in ns), 1)
                              for r in runs[k]]))
    out = {"seeds": seeds, "images": len(names)}
    metrics = {"dice": lambda k, ns: 100 * float(np.mean([dice[k][n] for n in ns])),
               "pore_f1": f1, "pore_recall": recall,
               "pore_fraction_mae_pp": lambda k, ns: 100 * float(np.mean([err[k][n] for n in ns]))}
    for m, fn in metrics.items():
        out[m] = {"baseline": fn("baseline", names), "elastic_grid": fn("elastic_grid", names),
                  "difference": fn("elastic_grid", names) - fn("baseline", names),
                  "ci": boot(names, lambda ns, fn=fn: fn("elastic_grid", ns) - fn("baseline", ns))}
    by = defaultdict(list)
    for n in names:
        by[GROUPS[n]].append(dice["elastic_grid"][n] - dice["baseline"][n])
    out["dice"]["wilcoxon_p_units"] = float(wilcoxon([np.mean(v) for v in by.values()]).pvalue)
    out["adopt"] = bool(out["dice"]["ci"][0] > 0 and out["pore_f1"]["difference"] >= 0)
    json.dump(out, open(RES / "augmentation_test.json", "w"), indent=1)
    for m in metrics:
        v = out[m]
        print(f"{m:22s} baseline {v['baseline']:6.2f}  elastic+grid {v['elastic_grid']:6.2f}  "
              f"diff {v['difference']:+.2f} ({v['ci'][0]:+.2f}, {v['ci'][1]:+.2f})")
    print(f"seeds {seeds}; Wilcoxon p (units) {out['dice']['wilcoxon_p_units']:.3f}; adopt: {out['adopt']}")


if __name__ == "__main__":
    main()
