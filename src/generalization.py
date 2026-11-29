"""Leave-one-group-out and random-versus-grouped cross-validation (Dice of the test images).

  loso         train on three file-name groups (precursors), test on the fourth
  cv5_random   the 5-fold scheme of cv5 with every image as its own group: zoom series cross folds
The leakage is the Dice of cv5_random minus the Dice of cv5 (same model, recipe and seed), overall and for
the test images whose zoom series has an image in the training set. 95 % intervals: cluster bootstrap
over the zoom-series units.

Usage:  python -m src.generalization      (after scripts/phase11.sh)
Writes results/generalization.json.
"""

import json
from collections import defaultdict

import numpy as np

from src.data import PROJECT_ROOT

RES = PROJECT_ROOT / "results"
GROUPS = json.load(open(PROJECT_ROOT / "splits" / "groups.json"))
MODELS = ("TinyNetD-FPN", "FPN-R50")


def per_image(model, split, folds, seed=0):
    out = {}
    for f in folds:
        p = RES / "ours" / model / f"{split}-f{f}_seed{seed}.json"
        if p.exists():
            for r in json.load(open(p))["per_image"]:
                out[r["name"]] = r["dice"]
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
    splits = json.load(open(PROJECT_ROOT / "splits" / "cv5_random.json"))
    leaked = set()
    for f in splits:
        tr = {GROUPS[n] for n in f["train"]}
        leaked |= {n for n in f["test"] if GROUPS[n] in tr}
    out = {"leaked_test_images": len(leaked)}
    for m in MODELS:
        g, r = per_image(m, "cv5", range(5)), per_image(m, "cv5_random", range(5))
        res = {}
        if g and r:
            ns = sorted(set(g) & set(r))
            diff = lambda xs: 100 * float(np.mean([r[n] - g[n] for n in xs]))
            lk = [n for n in ns if n in leaked]
            res["random_minus_grouped"] = [diff(ns)] + boot(ns, diff)
            res["random_minus_grouped_leaked"] = [diff(lk)] + boot(lk, diff)
            res["grouped"], res["random"] = 100 * float(np.mean([g[n] for n in ns])), 100 * float(np.mean([r[n] for n in ns]))
        lo = {}
        L = json.load(open(PROJECT_ROOT / "splits" / "loso.json"))
        for f, fold in enumerate(L):
            d = per_image(m, "loso", [f])
            if d:
                lo[fold["held_out_series"]] = 100 * float(np.mean(list(d.values())))
        if lo:
            res["loso"] = lo
            res["loso_mean"] = float(np.mean(list(lo.values())))
        out[m] = res
    json.dump(out, open(RES / "generalization.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
