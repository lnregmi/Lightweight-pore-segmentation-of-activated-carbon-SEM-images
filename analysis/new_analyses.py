"""Post hoc analyses for the manuscript, computed only from stored per-image results (no retraining).
  A  multi-metric comparison: TinyNetD-FPN (unified recipe) vs the published pipeline, leak-free CV
  B  equivalence: TinyNetD-FPN vs FPN-R50 (unified recipe), 90% and 95% cluster-bootstrap intervals
  C  stratified differences by magnification band and labelled pore fraction
Usage: python -I new_analyses.py <repo root> <out json>
"""
import glob
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

ROOT, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, ROOT)
from src.summarize import holm  # noqa: E402

groups = json.load(open(f"{ROOT}/splits/groups.json"))
meta = {}
import csv  # noqa: E402
for r in csv.DictReader(open(f"{ROOT}/data/metadata.csv")):
    meta[r["name"]] = float(r["magnification"])


def rows(pattern, kind):
    out = defaultdict(list)  # name -> list of rows (one per run)
    for f in sorted(glob.glob(pattern)):
        r = json.load(open(f))
        for row in (r["per_image"] if kind == "ours" else r["final"]["native_resolution_per_image"]):
            out[row["name"]].append(row)
    return out


def ok(x):
    return x is not None and not (isinstance(x, float) and np.isnan(x))


def per_image(rs, key):
    """Per-image mean over runs, skipping undefined values (W1 is undefined for an image without pores)."""
    return {n: float(np.mean([r[key] for r in v if ok(r.get(key))])) for n, v in rs.items()
            if any(ok(r.get(key)) for r in v)}


def porosity_err(rs):
    return {n: float(np.mean([abs(r["porosity_pred"] - r["porosity_gt"]) for r in v])) * 100 for n, v in rs.items()}


def cluster_ci(diff, ids, level=95, draws=10000, seed=0):
    u = np.unique(ids)
    tot = np.array([diff[ids == g].sum() for g in u]); cnt = np.array([(ids == g).sum() for g in u])
    pick = np.random.default_rng(seed).integers(0, len(u), (draws, len(u)))
    a = (100 - level) / 2
    return np.percentile(tot[pick].sum(1) / cnt[pick].sum(1), [a, 100 - a]).tolist()


def paired(a, b, scale=1.0, level=95):
    names = sorted(set(a) & set(b))
    x = np.array([a[n] for n in names]) * scale; y = np.array([b[n] for n in names]) * scale
    ids = np.array([groups[n] for n in names]); u = np.unique(ids)
    gx = np.array([x[ids == g].mean() for g in u]); gy = np.array([y[ids == g].mean() for g in u])
    return {"a": float(x.mean()), "b": float(y.mean()), "diff": float((x - y).mean()),
            "ci": cluster_ci(x - y, ids, level), "p": float(wilcoxon(gx, gy).pvalue), "n": len(names), "units": len(u)}


def pooled_f1(rs, names):
    m = sum(np.mean([r["pores_matched"] for r in rs[n]]) for n in names)
    p = sum(np.mean([r["pores_pred"] for r in rs[n]]) for n in names)
    g = sum(np.mean([r["pores_gt"] for r in rs[n]]) for n in names)
    pr, rc = m / max(p, 1e-9), m / max(g, 1e-9)
    return 2 * pr * rc / max(pr + rc, 1e-12)


def f1_diff(ra, rb, draws=10000, seed=0):
    names = sorted(set(ra) & set(rb)); ids = np.array([groups[n] for n in names]); u = np.unique(ids)
    by = {g: [n for n, i in zip(names, ids) if i == g] for g in u}
    rng = np.random.default_rng(seed); vals = []
    for _ in range(draws):
        sel = [n for g in rng.choice(u, len(u)) for n in by[g]]
        vals.append(pooled_f1(ra, sel) - pooled_f1(rb, sel))
    return {"a": 100 * pooled_f1(ra, names), "b": 100 * pooled_f1(rb, names),
            "diff": 100 * (pooled_f1(ra, names) - pooled_f1(rb, names)), "ci": (100 * np.percentile(vals, [2.5, 97.5])).tolist()}


tiny = rows(f"{ROOT}/results/ours/TinyNetD-FPN/cv5-*.json", "ours")
fpn = rows(f"{ROOT}/results/ours/FPN-R50/cv5-*.json", "ours")
PUB = ["DeepLabV3Plus-R50", "FPN-R50", "UNet-R50", "MONAI-UNet"]
pub = {m: rows(f"{ROOT}/results/paper_protocol/{m}/cv5-*.json", "paper") for m in PUB}
out = {"A": {}, "B": {}, "C": {}}

# A: every metric, Holm over the four published models within each metric
metrics = {"dice": ("dice", 100), "iou": ("iou", 100), "boundary_f1": ("boundary_f1", 100), "psd_w1": ("psd_w1", 1)}
for label, (key, scale) in metrics.items():
    tests = {m: paired(per_image(tiny, key), per_image(pub[m], key), scale) for m in PUB}
    for m, p in zip(PUB, holm([tests[m]["p"] for m in PUB])):
        tests[m]["p_holm"] = p
    out["A"][label] = tests
tests = {m: paired(porosity_err(tiny), porosity_err(pub[m])) for m in PUB}
for m, p in zip(PUB, holm([tests[m]["p"] for m in PUB])):
    tests[m]["p_holm"] = p
out["A"]["porosity_err_pp"] = tests
out["A"]["pore_f1_raw"] = {m: f1_diff(tiny, pub[m]) for m in PUB}

# B: equivalence of Dice, porosity error and boundary F1 with FPN-R50 (unified recipe)
for label, a, b in (("dice", per_image(tiny, "dice"), per_image(fpn, "dice")),
                    ("porosity_err_pp", porosity_err(tiny), porosity_err(fpn))):
    scale = 100 if label == "dice" else 1
    r95, r90 = paired(a, b, scale, 95), paired(a, b, scale, 90)
    out["B"][label] = {**r95, "ci90": r90["ci"], "margin_equivalent": float(max(abs(r90["ci"][0]), abs(r90["ci"][1])))}

# C: strata (Dice), tiny - FPN-R50 and tiny - published DeepLabV3+
dice_t, dice_f, dice_d = per_image(tiny, "dice"), per_image(fpn, "dice"), per_image(pub["DeepLabV3Plus-R50"], "dice")
frac = {n: float(np.mean([r["porosity_gt"] for r in v])) for n, v in tiny.items()}
bands = {"< 2k": (0, 2e3), "2k-10k": (2e3, 1e4), "10k-50k": (1e4, 5e4), ">= 50k": (5e4, 1e12)}
fracs = {"< 4%": (0, 0.04), "4-12%": (0.04, 0.12), ">= 12%": (0.12, 1.1)}
for kind, strata, value in (("magnification", bands, meta), ("pore_fraction", fracs, frac)):
    out["C"][kind] = {}
    for label, (lo, hi) in strata.items():
        names = [n for n in dice_t if lo <= value[n] < hi]
        ids = np.array([groups[n] for n in names])
        entry = {"images": len(names), "units": int(len(np.unique(ids)))}
        for ref_label, ref in (("vs_fpn_r50", dice_f), ("vs_published_deeplab", dice_d)):
            d = 100 * np.array([dice_t[n] - ref[n] for n in names])
            entry[ref_label] = {"diff": float(d.mean()), "ci": cluster_ci(d, ids)}
        entry["tiny"] = 100 * float(np.mean([dice_t[n] for n in names]))
        entry["fpn_r50"] = 100 * float(np.mean([dice_f[n] for n in names]))
        entry["published_deeplab"] = 100 * float(np.mean([dice_d[n] for n in names]))
        out["C"][kind][label] = entry

json.dump(out, open(OUT, "w"), indent=1)
for k, v in out["A"].items():
    print(k, {m: (round(t["a"], 3), round(t["b"], 3), round(t["diff"], 3), [round(c, 3) for c in t["ci"]],
                  round(t.get("p_holm", float("nan")), 4)) for m, t in v.items()})
print("B", json.dumps(out["B"], indent=0)[:900])
for kind, v in out["C"].items():
    for label, e in v.items():
        print(kind, label, e["images"], e["units"], round(e["tiny"], 1), round(e["fpn_r50"], 1), round(e["published_deeplab"], 1),
              {k: (round(e[k]["diff"], 1), [round(c, 1) for c in e[k]["ci"]]) for k in ("vs_fpn_r50", "vs_published_deeplab")})
