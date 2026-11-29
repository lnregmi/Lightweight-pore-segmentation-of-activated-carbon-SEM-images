"""Measurement reliability from the saved out-of-fold results (no training).

  A  group-aware conformal intervals calibrated on out-of-fold test residuals of the other folds,
     never on the validation images of model selection; every zoom-series unit has weight 1
  B  clustered Bland-Altman analysis (variance components over zoom-series units) and heteroscedasticity
  C  cluster-bootstrap 95 % intervals of the main metrics and of the paired differences to FPN-R50
  D  pore detectability against pixel area, physical diameter and magnification; false positives and negatives
  E  three-seed pore measures
  F  areal pore fraction, pore density and size heterogeneity of the label masks by file-name group

Outputs results/measurement_analysis.json and results/figures/detectability.{png,pdf}.
Usage:  python -m src.measurement_analysis
"""

import json
import math
from collections import defaultdict

import numpy as np

from src.data import PROJECT_ROOT
from src.phase10 import EPS, intervals, load_results, metadata, score

RES = PROJECT_ROOT / "results"
GROUPS = json.load(open(PROJECT_ROOT / "splits" / "groups.json"))
BOOT, SEED, ALPHA = 2000, 0, 0.10
MODELS = ("TinyNetD-FPN", "FPN-R50", "TinyNetD-FPN.int8")
BANDS = ((0, 2e3), (2e3, 1e4), (1e4, 5e4), (5e4, float("inf")))
AREA_BINS = ("< 100 px", "100-1000 px", ">= 1000 px")
REP_AREA = (50.0, 10 ** 2.5, 10 ** 3.5)   # representative area of each bin [px]


def series_of():
    import csv
    return {r["name"]: r["series"] for r in csv.DictReader(open(PROJECT_ROOT / "data" / "metadata.csv"))}


def cluster_boot(names, stat, boot=BOOT, seed=SEED):
    """95 % percentile interval of stat(list of names) over bootstrap resamples of zoom-series units."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for n in names:
        by[GROUPS[n]].append(n)
    keys = sorted(by)
    draws = []
    for _ in range(boot):
        pick = rng.integers(0, len(keys), len(keys))
        draws.append(stat([n for i in pick for n in by[keys[i]]]))
    draws = np.asarray(draws, float)
    return [float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))]


# ----------------------------------------------------------------------------- A
def weighted_quantile(scores, weights, alpha):
    """Smallest score whose cumulative weight reaches (1 - alpha)(G + 1), G: total weight (= number of units)."""
    o = np.argsort(scores)
    s, w = np.asarray(scores)[o], np.asarray(weights)[o]
    target = (1 - alpha) * (w.sum() + 1)
    c = np.cumsum(w)
    i = np.searchsorted(c, target - 1e-12)
    return float("inf") if i >= len(s) else float(s[i])


def group_conformal(test: dict, kind="scaled", alpha=ALPHA, unit_max=False):
    """Fold k: calibrate on the out-of-fold residuals of folds != k (weight 1 per zoom-series unit, or the
    largest score of each unit if unit_max), apply to fold k."""
    out = {}
    for fold in sorted({r["fold"] for r in test.values()}):
        cal = {n: r for n, r in test.items() if r["fold"] != fold}
        sc = {n: float(score(r["p_hat"], r["p"], kind)) for n, r in cal.items()}
        per = defaultdict(list)
        for n in cal:
            per[GROUPS[n]].append(n)
        if unit_max:
            s = [max(sc[n] for n in v) for v in per.values()]
            q = weighted_quantile(s, np.ones(len(s)), alpha)
        else:
            s = [sc[n] for n in cal]
            w = [1 / len(per[GROUPS[n]]) for n in cal]
            q = weighted_quantile(s, w, alpha)
        names = [n for n, r in test.items() if r["fold"] == fold]
        lo, hi = intervals([test[n]["p_hat"] for n in names], q, kind)
        for n, a, b in zip(names, lo, hi):
            p = test[n]["p"]
            out[n] = {"fold": fold, "q": q, "lo": float(a), "hi": float(b), "p": p, "p_hat": test[n]["p_hat"],
                      "covered": bool(a - 1e-12 <= p <= b + 1e-12), "width": float(b - a)}
    return out


def summarize_iv(iv):
    names = list(iv)
    cov = lambda ns: float(np.mean([iv[n]["covered"] for n in ns]))
    by = defaultdict(list)
    for n in names:
        by[GROUPS[n]].append(iv[n]["covered"])
    unit_cov = [np.mean(v) for v in by.values()]
    return {"coverage": cov(names), "coverage_ci": cluster_boot(names, cov),
            "unit_mean_coverage": float(np.mean(unit_cov)),
            "units_fully_covered": float(np.mean([all(v) for v in by.values()])),
            "median_width_pp": float(100 * np.median([iv[n]["width"] for n in names])),
            "mean_width_pp": float(100 * np.mean([iv[n]["width"] for n in names]))}


# ----------------------------------------------------------------------------- B
def clustered_ba(d: dict):
    """Bias and 95 % limits of agreement with between- and within-unit variance (Bland & Altman 2007)."""
    by = defaultdict(list)
    for n, v in d.items():
        by[GROUPS[n]].append(v)
    vals = list(by.values())
    n, k = sum(map(len, vals)), len(vals)
    allv = np.concatenate([np.asarray(v) for v in vals])
    bias = float(allv.mean())
    ssw = sum(((np.asarray(v) - np.mean(v)) ** 2).sum() for v in vals)
    ssb = sum(len(v) * (np.mean(v) - bias) ** 2 for v in vals)
    msw = ssw / max(n - k, 1)
    msb = ssb / max(k - 1, 1)
    m = sum(map(len, vals))
    n0 = (m ** 2 - sum(len(v) ** 2 for v in vals)) / ((k - 1) * m)
    s2b = max((msb - msw) / n0, 0.0)
    sd = math.sqrt(s2b + msw)
    return {"bias": bias, "sd_total": sd, "sd_between": math.sqrt(s2b), "sd_within": math.sqrt(msw),
            "loa": [bias - 1.96 * sd, bias + 1.96 * sd], "naive_sd": float(allv.std(ddof=1))}


def heteroscedasticity(rows):
    from scipy.stats import spearmanr
    mean = np.array([(r["p_hat"] + r["p"]) / 2 for r in rows.values()]) * 100
    diff = np.array([r["p_hat"] - r["p"] for r in rows.values()]) * 100
    rho, pv = spearmanr(mean, np.abs(diff))
    slope = float(np.polyfit(mean, np.abs(diff), 1)[0])
    t = np.percentile(mean, [100 / 3, 200 / 3])
    tert = []
    for lo, hi in ((-1, t[0]), (t[0], t[1]), (t[1], 101)):
        sel = (mean > lo) & (mean <= hi)
        tert.append({"range_pp": [float(mean[sel].min()), float(mean[sel].max())], "n": int(sel.sum()),
                     "sd_pp": float(diff[sel].std(ddof=1)), "mae_pp": float(np.abs(diff[sel]).mean())})
    rel = np.abs(diff) / np.maximum(mean, 1e-9)
    return {"spearman_absdiff_mean": float(rho), "p": float(pv), "slope_absdiff_per_pp": slope, "tertiles": tert,
            "median_relative_abs_err": float(np.median(rel))}


# ----------------------------------------------------------------------------- C, D
def filter_rows(model, setting="any"):
    F = json.load(open(RES / "phase4_filter.json"))
    x = F["models"][model]
    cols = F["cols"]
    return {n: dict(zip(cols, r)) for n, r in zip(x["test_names"], x["test_rows"][setting])}


def per_image(model, seed=0):
    out = {}
    for f in range(5):
        r = json.load(open(RES / "ours" / model / f"cv5-f{f}_seed{seed}.json"))
        for p in r["per_image"]:
            out[p["name"]] = p
    return out


def pore_f1(rows, ns):
    m = sum(rows[n]["matched"] for n in ns)
    return 200 * m / max(sum(rows[n]["pred"] + rows[n]["gt"] for n in ns), 1)


def main_metric_cis(res):
    def seed_mean(model):
        ps = [per_image(model, sd) for sd in (0, 1, 2)]
        return {n: {"dice": float(np.mean([p[n]["dice"] for p in ps]))} for n in ps[0]}
    t, h = seed_mean("TinyNetD-FPN"), seed_mean("FPN-R50")
    ft, fh = filter_rows("TinyNetD-FPN"), filter_rows("FPN-R50")
    mt, mh = res["TinyNetD-FPN"]["test"], res["FPN-R50"]["test"]
    names = sorted(t)
    w1 = lambda rows: (lambda ns: float(np.median([rows[n]["psd_w1"] for n in ns if rows[n]["psd_w1"] == rows[n]["psd_w1"]])))
    metrics = {
        "dice_mean": (lambda rows: lambda ns: 100 * float(np.mean([rows[n]["dice"] for n in ns])), t, h),
        "pore_f1": (lambda rows: lambda ns: pore_f1(rows, ns), ft, fh),
        "porosity_mae_pp": (lambda rows: lambda ns: 100 * float(np.mean([abs(rows[n]["p_hat"] - rows[n]["p"]) for n in ns])), mt, mh),
    }
    out = {}
    for key, (mk, a, b) in metrics.items():
        out[key] = {"TinyNetD-FPN": [mk(a)(names)] + cluster_boot(names, mk(a)),
                    "FPN-R50": [mk(b)(names)] + cluster_boot(names, mk(b)),
                    "difference": [mk(a)(names) - mk(b)(names)] + cluster_boot(names, lambda ns: mk(a)(ns) - mk(b)(ns))}
    return out


def detectability(meta):
    out = {}
    for model in ("TinyNetD-FPN", "FPN-R50"):
        rows = filter_rows(model)
        names = sorted(rows)
        res = {"by_area": [], "by_band": [], "by_diameter": []}
        for b, lab in enumerate(AREA_BINS):
            g = sum(rows[n][f"gt_bin{b}"] for n in names)
            m = sum(rows[n][f"matched_bin{b}"] for n in names)
            res["by_area"].append({"bin": lab, "gt": int(g), "matched": int(m), "recall": m / max(g, 1),
                                   "ci": cluster_boot(names, lambda ns, b=b: sum(rows[n][f"matched_bin{b}"] for n in ns) /
                                                      max(sum(rows[n][f"gt_bin{b}"] for n in ns), 1))})
        for lo, hi in BANDS:
            ns = [n for n in names if lo <= meta[n]["mag"] < hi]
            g = sum(rows[n]["gt"] for n in ns)
            res["by_band"].append({
                "band": [lo, hi], "images": len(ns), "gt": int(g), "pred": int(sum(rows[n]["pred"] for n in ns)),
                "recall": sum(rows[n]["matched"] for n in ns) / max(g, 1),
                "precision": sum(rows[n]["matched"] for n in ns) / max(sum(rows[n]["pred"] for n in ns), 1),
                "f1": pore_f1(rows, ns),
                "recall_large": sum(rows[n]["matched_bin2"] for n in ns) / max(sum(rows[n]["gt_bin2"] for n in ns), 1),
                "pixel_fp_share": sum(rows[n]["fp"] for n in ns) / max(sum(rows[n]["fp"] + rows[n]["fn"] for n in ns), 1)})
        # recall against the physical diameter: each (image, area bin) at its representative diameter
        edges = np.arange(0.5, 4.6, 0.5)
        g, m = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
        for n in names:
            for b in range(3):
                d = math.log10(2 * math.sqrt(REP_AREA[b] / math.pi) * meta[n]["nm"])
                i = np.searchsorted(edges, d) - 1
                if 0 <= i < len(g):
                    g[i] += rows[n][f"gt_bin{b}"]
                    m[i] += rows[n][f"matched_bin{b}"]
        res["by_diameter"] = [{"log10_nm": [float(edges[i]), float(edges[i + 1])], "gt": int(g[i]), "matched": int(m[i]),
                               "recall": float(m[i] / g[i]) if g[i] else None} for i in range(len(g))]
        tot = {k: int(sum(rows[n][k] for n in names)) for k in ("pred", "gt", "matched", "tp", "fp", "fn")}
        res["errors"] = {**tot, "instance_fp": tot["pred"] - tot["matched"], "instance_fn": tot["gt"] - tot["matched"],
                         "pixel_precision": tot["tp"] / (tot["tp"] + tot["fp"]), "pixel_recall": tot["tp"] / (tot["tp"] + tot["fn"])}
        out[model] = res
    # IoU of a disk of diameter d px whose predicted boundary lies delta px outside
    out["iou_shift"] = {str(d): {str(dl): (d / (d + 2 * dl)) ** 2 for dl in (1, 2)} for d in (4, 8, 11.3, 20, 36, 64)}
    return out


# ----------------------------------------------------------------------------- E
def three_seeds():
    out = {}
    for model in ("TinyNetD-FPN", "FPN-R50"):
        per = []
        for seed in (0, 1, 2):
            p = per_image(model, seed)
            ns = sorted(p)
            m = sum(p[n]["pores_matched"] for n in ns)
            per.append({"seed": seed, "dice": 100 * float(np.mean([p[n]["dice"] for n in ns])),
                        "pore_f1": 200 * m / sum(p[n]["pores_pred"] + p[n]["pores_gt"] for n in ns),
                        "pore_recall": 100 * m / sum(p[n]["pores_gt"] for n in ns),
                        "porosity_mae_pp": 100 * float(np.mean([abs(p[n]["porosity_pred"] - p[n]["porosity_gt"]) for n in ns])),
                        "w1_median": float(np.nanmedian([p[n]["psd_w1"] for n in ns]))})
        agg = {k: [float(np.mean([s[k] for s in per])), float(np.std([s[k] for s in per], ddof=1))]
               for k in ("dice", "pore_f1", "pore_recall", "porosity_mae_pp", "w1_median")}
        out[model] = {"seeds": per, "mean_sd": agg}
    return out


# ----------------------------------------------------------------------------- F
def label_groups(meta):
    M = json.load(open(RES / "phase4_metrology.json"))["labels"]
    ser = series_of()
    out = {}
    for grp in sorted({ser[n] for n in M}):
        ns = [n for n in M if ser[n] == grp]
        phi = np.array([float(M[n]["porosity"]) for n in ns])
        # pores >= 100 nm in images whose pixel size is <= 10 nm (>= 10 px across): count per um^2
        dens, diam = [], []
        for n in ns:
            s = meta[n]["nm"]
            d = np.asarray(json.loads(M[n]["diameters_nm"]) if isinstance(M[n]["diameters_nm"], str) else M[n]["diameters_nm"], float)
            if s <= 10:
                area_um2 = 896 * 1280 * (s / 1000) ** 2
                dens.append(float((d >= 100).sum() / area_um2))
            diam.extend(d.tolist())
        diam = np.asarray(diam)
        by = defaultdict(list)
        for n, p in zip(ns, phi):
            by[GROUPS[n]].append(p)
        unit_phi = np.array([np.mean(v) for v in by.values()])
        out[grp] = {"images": len(ns), "units": len(by), "areal_fraction_mean": float(phi.mean()),
                    "areal_fraction_median": float(np.median(phi)),
                    "areal_fraction_unit_cv": float(unit_phi.std(ddof=1) / unit_phi.mean()) if len(unit_phi) > 1 else None,
                    "density_images": len(dens), "density_ge100nm_per_um2_median": float(np.median(dens)) if dens else None,
                    "pores": int(len(diam)), "d_median_nm": float(np.median(diam)) if len(diam) else None,
                    "d_iqr_decades": float(np.subtract(*np.percentile(np.log10(diam), [75, 25]))) if len(diam) > 3 else None}
    return out


# ----------------------------------------------------------------------------- figure
def figure(det):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.summarize_phase4 import BLUE, DOUBLE_IN, INK, ORANGE, elsevier_style
    elsevier_style()
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_IN, 2.3), layout="constrained")

    def cap(ax, t):
        ax.annotate(t, xy=(0.5, 0), xycoords=lambda r, a=ax: a.xaxis.get_tightbbox(r), xytext=(0, -3),
                    textcoords="offset points", ha="center", va="top", fontsize=7.5, annotation_clip=False)
    for model, color, off, lab in (("TinyNetD-FPN", BLUE, -0.17, "TinyNetD-FPN"), ("FPN-R50", ORANGE, 0.17, "FPN-R50")):
        r = det[model]
        x = np.arange(3)
        rec = [100 * b["recall"] for b in r["by_area"]]
        lo = [rec[i] - 100 * r["by_area"][i]["ci"][0] for i in range(3)]
        hi = [100 * r["by_area"][i]["ci"][1] - rec[i] for i in range(3)]
        axes[0].bar(x + off, rec, 0.32, color=color, yerr=[lo, hi], capsize=2, error_kw={"linewidth": 0.7}, label=lab)
        dd = [b for b in r["by_diameter"] if b["gt"] >= 10]
        xc = [10 ** np.mean(b["log10_nm"]) for b in dd]
        axes[1].plot(xc, [100 * b["recall"] for b in dd], color=color, marker="o", markersize=3, linewidth=1.1, label=lab)
        bands = r["by_band"]
        xb = np.arange(len(bands))
        axes[2].plot(xb, [100 * b["recall"] for b in bands], color=color, marker="o", markersize=3, linewidth=1.1, label=f"{lab}, recall")
        axes[2].plot(xb, [100 * b["precision"] for b in bands], color=color, marker="s", markersize=3, linewidth=1.0,
                     linestyle="--", label=f"{lab}, precision")
    axes[0].set_xticks(np.arange(3), [f"{a}\n({det['TinyNetD-FPN']['by_area'][i]['gt']} pores)" for i, a in enumerate(AREA_BINS)], fontsize=6.3)
    axes[0].set_ylabel("Pore recall [%]"); axes[0].set_ylim(0, 100); axes[0].legend(frameon=False, fontsize=6.3, loc="upper left")
    cap(axes[0], "(a) Pixel area of the labelled pore")
    axes[1].set_xscale("log"); axes[1].set_ylabel("Pore recall [%]"); axes[1].set_ylim(0, 100)
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[1].set_xlabel("Equivalent diameter [nm]")
    cap(axes[1], "(b) Physical diameter")
    labels = ["<2k", "2k–10k", "10k–50k", "≥50k"]
    axes[2].set_xticks(np.arange(4), labels, fontsize=6.3)
    axes[2].set_xlabel("Magnification [×]")
    axes[2].set_ylabel("Pore recall, precision [%]"); axes[2].set_ylim(0, 100)
    axes[2].legend(frameon=False, fontsize=5.8, loc="lower right", ncol=1)
    cap(axes[2], "(c) Magnification band")
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    d = RES / "figures"
    fig.savefig(d / "detectability.pdf"); fig.savefig(d / "detectability.png", dpi=600)
    plt.close(fig)


def main():
    edges, res = load_results()
    meta = metadata()
    out = {"conformal": {}, "bland_altman": {}, "heteroscedasticity": {}}
    for model in MODELS:
        test = res[model]["test"]
        for kind in ("scaled", "absolute"):
            for um in (False, True):
                key = f"{model}|{kind}|{'unit-max' if um else 'unit-weighted'}"
                out["conformal"][key] = summarize_iv(group_conformal(test, kind, ALPHA, um))
        d = {n: 100 * (r["p_hat"] - r["p"]) for n, r in test.items()}
        ba = clustered_ba(d)
        ba["bias_ci"] = cluster_boot(list(d), lambda ns: float(np.mean([d[n] for n in ns])))
        ba["loa_ci"] = [cluster_boot(list(d), lambda ns, s=s: clustered_ba({n: d[n] for n in ns})["loa"][s]) for s in (0, 1)]
        out["bland_altman"][model] = ba
        out["heteroscedasticity"][model] = heteroscedasticity(test)
    tiny = res["TinyNetD-FPN"]["test"]
    out["w1_median"] = {m: [float(np.median([x for x in [per_image(m)[n]["psd_w1"] for n in tiny] if x == x]))] +
                        cluster_boot(list(tiny), lambda ns, m=m, p=per_image(m): float(np.nanmedian([p[n]["psd_w1"] for n in ns])))
                        for m in ("TinyNetD-FPN", "FPN-R50")}
    out["main_metrics"] = main_metric_cis(res)
    out["detectability"] = detectability(meta)
    out["three_seeds"] = three_seeds()
    out["label_groups"] = label_groups(meta)
    json.dump(out, open(RES / "measurement_analysis.json", "w"), indent=1)
    figure(out["detectability"])
    print(json.dumps({k: out[k] for k in ("conformal", "bland_altman", "heteroscedasticity", "w1_median", "main_metrics",
                                          "three_seeds", "label_groups")}, indent=1)[:9000])
    d = out["detectability"]
    for m in ("TinyNetD-FPN", "FPN-R50"):
        print(m, [(b["bin"], round(100 * b["recall"], 1), [round(100 * c, 1) for c in b["ci"]]) for b in d[m]["by_area"]])
        print(" diam", [(b["log10_nm"], b["gt"], None if b["recall"] is None else round(100 * b["recall"], 1)) for b in d[m]["by_diameter"]])
        print(" band", [(b["band"][0], b["images"], b["gt"], round(100 * b["recall"], 1), round(100 * b["precision"], 1), round(100 * b["recall_large"], 1)) for b in d[m]["by_band"]])
        print(" err", d[m]["errors"])
    print(d["iou_shift"])


if __name__ == "__main__":
    main()
