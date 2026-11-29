"""Phase 10: multiscale pore-size distributions from zoom series, and conformal porosity intervals.

Runs on saved results only (results/phase4_metrology.json, splits/, data/metadata.csv); no images,
no GPU.

A. Multiscale pore-size distribution (PSD)
   Each image measures pores only within its window of diameters: from its resolvability floor
   (the stored floor_nm) up to d_max = H * s / K, the largest local thickness that the frame
   height can hold without truncation (K = 4; sensitivity K = 2 and 8). The area fraction of a
   bin of local thickness, phi_b = pore pixels in the bin / image pixels, is scale-free, so that
   images of different magnifications can be pooled bin by bin over the images whose window
   contains the bin, weighted by their physical area:
       phi_b = sum_i c_ib s_i^2 / sum_i H W s_i^2   over images i with b in their window.
   The sum of phi_b over the union of windows is the porosity of all resolvable pores of a set of
   images. Sets: every zoom series with two or more images (span gained over its best single
   image; agreement of predicted and labelled distributions), and every material class
   (precursor code x hundreds digit of the file number, i.e. probably the activation temperature).

B. Conformal porosity intervals
   Split conformal prediction per fold: the validation images of fold k calibrate the scores of
   the fold-k model, and the intervals apply to the test images of fold k. Scores: absolute,
   |p_hat - p|, and scaled, |p_hat - p| / (p_hat + eps) (primary, eps = 0.02). Coverage target
   1 - alpha, alpha = 0.10 (primary) and 0.05. Coverage and width on all 127 test images, by
   magnification band and porosity tertile, with 95 % intervals from the bootstrap over zoom series.

Writes results/phase10.json, results/phase10_summary.md and results/figures/phase10_*.{png,pdf}.

Usage:  python -m src.phase10
"""

import csv
import json
import math
import re
from collections import defaultdict

import numpy as np

from src.data import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "results"
OUT_JSON, OUT_MD = RESULTS / "phase10.json", RESULTS / "phase10_summary.md"
H, W = 896, 1280
K_MAIN, K_SENS = 4.0, (2.0, 8.0)
EPS, ALPHAS = 0.02, (0.10, 0.05)
EFFECTIVE_D_PX = 2 * math.sqrt(100 / math.pi)   # equivalent diameter of 100 px: the smallest pores the networks detect
MODELS = ("TinyNetD-FPN", "FPN-R50", "TinyNetD-FPN.int8")
BOOT, SEED = 1000, 0
TEMPERATURE_SERIES = {"P": "Peach stone (P)", "U": "Unsuffixed 3-digit (U)"}


# ----------------------------------------------------------------------------- loading
def _num(x):
    return json.loads(x) if isinstance(x, str) else x


def load_results(path=RESULTS / "phase4_metrology.json"):
    m = json.load(open(path))
    edges = np.asarray(m["psd_edges"], float)
    out = {}
    for model, roles in m["models"].items():
        out[model] = {role: {name: {"fold": int(r["fold"]), "p_hat": float(r["porosity_pred"]), "p": float(r["porosity_gt"]),
                                    "psd_pred": np.asarray(_num(r["psd_pred"]), float),
                                    "psd_gt": np.asarray(_num(r["psd_gt"]), float), "floor_nm": float(r["floor_nm"])}
                             for name, r in rows.items()} for role, rows in roles.items()}
    return edges, out


def metadata(path=PROJECT_ROOT / "data" / "metadata.csv"):
    return {r["name"]: {"nm": float(r["nm_per_px"]), "mag": float(r["magnification"])} for r in csv.DictReader(open(path))}


def material_class(name: str) -> str:
    """Precursor code and hundreds digit: 'P5' (peach, probably 500 C), 'U4' (unsuffixed 3-digit), 'W4', 'mo', 'U'."""
    m = re.fullmatch(r"([a-z]*)(\d+)([A-Za-z]*)", name)
    pre, num, suf = m.groups()
    code = (pre + suf) or "U"
    if code in ("P", "W", "U") and len(num) == 3:
        return f"{code}{num[0]}"
    return code


# ----------------------------------------------------------------------------- A. multiscale PSD
def window(edges: np.ndarray, floor_nm: float, nm: float, k: float = K_MAIN, height: int = H) -> np.ndarray:
    """Bins whose whole width lies between the floor and the largest untruncated thickness H s / k."""
    lo, hi = math.log10(floor_nm), math.log10(height * nm / k)
    return (edges[:-1] >= lo - 1e-9) & (edges[1:] <= hi + 1e-9)


def pooled(items, edges, k: float = K_MAIN, key: str = "psd_gt"):
    """Pooled area fraction per bin over images whose window holds the bin.

    items: iterable of dicts with keys nm, floor_nm and key (pixel counts per bin).
    Returns phi (nan where no image covers the bin) and the number of images per bin."""
    nb = len(edges) - 1
    num, den, n = np.zeros(nb), np.zeros(nb), np.zeros(nb, int)
    for it in items:
        ok = window(edges, it["floor_nm"], it["nm"], k)
        s2 = it["nm"] ** 2
        num[ok] += np.asarray(it[key], float)[:nb][ok] * s2
        den[ok] += H * W * s2
        n[ok] += 1
    phi = np.full(nb, np.nan)
    phi[den > 0] = num[den > 0] / den[den > 0]
    return phi, n


def span_decades(covered: np.ndarray, edges: np.ndarray) -> float:
    return float(np.sum(np.diff(edges)[covered]))


def w1_decades(a: np.ndarray, b: np.ndarray, edges: np.ndarray) -> float:
    """Wasserstein-1 distance in decades between two binned distributions on the same bins (nan bins dropped)."""
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b, width = np.where(ok, a, 0.0), np.where(ok, b, 0.0), np.diff(edges)
    if a.sum() <= 0 or b.sum() <= 0:
        return float("nan")
    return float(np.sum(np.abs(np.cumsum(a / a.sum()) - np.cumsum(b / b.sum()))[:-1] * width[:-1]))


def median_decade(phi: np.ndarray, edges: np.ndarray, mask=None) -> float:
    """Area-weighted median of log10 d over the bins in mask (linear within the bin)."""
    p = np.where(np.isnan(phi), 0.0, phi)
    if mask is not None:
        p = np.where(mask, p, 0.0)
    if p.sum() <= 0:
        return float("nan")
    c = np.cumsum(p) / p.sum()
    b = int(np.searchsorted(c, 0.5))
    prev = c[b - 1] if b > 0 else 0.0
    frac = (0.5 - prev) / max(c[b] - prev, 1e-12)
    return float(edges[b] + frac * (edges[b + 1] - edges[b]))


def items_of(rows: dict, meta: dict, names) -> list[dict]:
    return [{"name": n, "nm": meta[n]["nm"], "floor_nm": rows[n]["floor_nm"], "psd_gt": rows[n]["psd_gt"],
             "psd_pred": rows[n]["psd_pred"]} for n in names]


def series_analysis(rows: dict, meta: dict, groups: dict, edges, k: float = K_MAIN) -> list[dict]:
    """Every zoom series with two or more test images: span gained and agreement with the labels."""
    by_group = defaultdict(list)
    for n in rows:
        by_group[groups[n]].append(n)
    out = []
    for g, names in sorted(by_group.items()):
        if len(names) < 2:
            continue
        it = items_of(rows, meta, names)
        gt, n = pooled(it, edges, k, "psd_gt")
        pr, _ = pooled(it, edges, k, "psd_pred")
        single = max(span_decades(window(edges, i["floor_nm"], i["nm"], k), edges) for i in it)
        out.append({"group": g, "images": len(names), "mags": sorted(meta[x]["mag"] for x in names),
                    "span": span_decades(n > 0, edges), "best_single_span": single,
                    "phi_gt": float(np.nansum(gt)), "phi_pred": float(np.nansum(pr)), "w1": w1_decades(pr, gt, edges),
                    "d50_gt": median_decade(gt, edges), "d50_pred": median_decade(pr, edges)})
    return out


def class_curves(rows: dict, meta: dict, edges, k: float = K_MAIN) -> dict:
    by_class = defaultdict(list)
    for n in rows:
        by_class[material_class(n)].append(n)
    out = {}
    for c, names in sorted(by_class.items()):
        it = items_of(rows, meta, names)
        gt, n = pooled(it, edges, k, "psd_gt")
        pr, _ = pooled(it, edges, k, "psd_pred")
        out[c] = {"names": sorted(names), "phi_gt": gt, "phi_pred": pr, "n": n}
    return out


def class_descriptors(rows, meta, groups, edges, classes, common, k=K_MAIN, boot=BOOT, seed=SEED) -> dict:
    """Porosity and median size of each class over a common window, with bootstrap over zoom series."""
    rng = np.random.default_rng(seed)
    out = {}
    for c in classes:
        names = [n for n in rows if material_class(n) == c]
        gid = defaultdict(list)
        for n in names:
            gid[groups[n]].append(n)
        keys = sorted(gid)

        def describe(sel):
            it = items_of(rows, meta, sel)
            res = {}
            for key in ("psd_gt", "psd_pred"):
                phi, _ = pooled(it, edges, k, key)
                ok = common & ~np.isnan(phi)
                res[key] = (float(np.nansum(np.where(ok, phi, 0.0))), median_decade(phi, edges, ok))
            return res

        point = describe(names)
        draws = defaultdict(list)
        for _ in range(boot):
            pick = rng.choice(len(keys), len(keys), replace=True)
            r = describe([n for i in pick for n in gid[keys[i]]])
            for key, (phi, d50) in r.items():
                draws[key + "_phi"].append(phi)
                draws[key + "_d50"].append(d50)
        ci = {key: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for key, v in draws.items()}
        out[c] = {"images": len(names), "series": len(keys),
                  "phi_gt": point["psd_gt"][0], "d50_gt": point["psd_gt"][1],
                  "phi_pred": point["psd_pred"][0], "d50_pred": point["psd_pred"][1], "ci": ci}
    return out


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------------------------- B. conformal intervals
def score(p_hat, p, kind: str, eps: float = EPS):
    p_hat, p = np.asarray(p_hat, float), np.asarray(p, float)
    r = np.abs(p_hat - p)
    return r if kind == "absolute" else r / (p_hat + eps)


def conformal_quantile(scores, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score; infinite if n is too small."""
    s = np.sort(np.asarray(scores, float))
    rank = math.ceil((len(s) + 1) * (1 - alpha))
    return float("inf") if rank > len(s) else float(s[rank - 1])


def intervals(p_hat, q: float, kind: str, eps: float = EPS):
    p_hat = np.asarray(p_hat, float)
    half = q * (np.ones_like(p_hat) if kind == "absolute" else p_hat + eps)
    return np.clip(p_hat - half, 0, 1), np.clip(p_hat + half, 0, 1)


def conformal(model_rows: dict, kind: str, alpha: float, eps: float = EPS) -> dict:
    """Per-fold split conformal: calibrate on fold k's validation images, apply to fold k's test images."""
    val, test = model_rows["val"], model_rows["test"]
    out = {}
    for fold in sorted({r["fold"] for r in test.values()}):
        cal = [r for r in val.values() if r["fold"] == fold]
        q = conformal_quantile(score([r["p_hat"] for r in cal], [r["p"] for r in cal], kind, eps), alpha)
        names = [n for n, r in test.items() if r["fold"] == fold]
        lo, hi = intervals([test[n]["p_hat"] for n in names], q, kind, eps)
        for n, a, b in zip(names, lo, hi):
            p = test[n]["p"]
            out[n] = {"fold": fold, "q": q, "lo": float(a), "hi": float(b), "p": p, "p_hat": test[n]["p_hat"],
                      "covered": bool(a - 1e-12 <= p <= b + 1e-12), "width": float(b - a)}
    return out


def group_bootstrap(values: dict, groups: dict, stat, boot=BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    gid = defaultdict(list)
    for n, v in values.items():
        gid[groups[n]].append(v)
    keys = sorted(gid)
    draws = []
    for _ in range(boot):
        pick = rng.choice(len(keys), len(keys), replace=True)
        draws.append(stat([v for i in pick for v in gid[keys[i]]]))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def summarize_intervals(iv: dict, groups: dict, meta: dict) -> dict:
    from src.summarize import MAGNIFICATION_BANDS
    cov = lambda rs: float(np.mean([r["covered"] for r in rs]))
    wid = lambda rs: float(100 * np.mean([r["width"] for r in rs]))
    rows = list(iv.values())
    res = {"coverage": cov(rows), "coverage_ci": group_bootstrap(iv, groups, cov), "mean_width_pp": wid(rows),
           "median_width_pp": float(100 * np.median([r["width"] for r in rows])), "strata": {}}
    for lo, hi in MAGNIFICATION_BANDS:
        sel = [r for n, r in iv.items() if lo <= meta[n]["mag"] < hi]
        if sel:
            res["strata"][f"mag {lo:g}-{hi:g}"] = {"n": len(sel), "coverage": cov(sel), "mean_width_pp": wid(sel)}
    t1, t2 = np.percentile([r["p"] for r in rows], [100 / 3, 200 / 3])
    for label, f in (("porosity low", lambda p: p < t1), ("porosity mid", lambda p: t1 <= p < t2), ("porosity high", lambda p: p >= t2)):
        sel = [r for r in rows if f(r["p"])]
        res["strata"][label] = {"n": len(sel), "coverage": cov(sel), "mean_width_pp": wid(sel)}
    return res


# ----------------------------------------------------------------------------- driver
def main():
    edges, res = load_results()
    meta = metadata()
    groups = json.load(open(PROJECT_ROOT / "splits" / "groups.json"))
    tiny = res["TinyNetD-FPN"]["test"]
    out = {"k": K_MAIN, "eps": EPS, "edges": edges.tolist()}

    # A. multiscale
    out["series"] = {}
    for k in (K_MAIN, *K_SENS):
        out["series"][str(k)] = series_analysis(tiny, meta, groups, edges, k)
    in_series = [n for n in tiny if sum(groups[m] == groups[n] for m in tiny) > 1]
    single = []
    for n in in_series:
        it = items_of(tiny, meta, [n])
        a, _ = pooled(it, edges, K_MAIN, "psd_gt")
        b, _ = pooled(it, edges, K_MAIN, "psd_pred")
        single.append(abs(np.nansum(b) - np.nansum(a)))
    out["single_window_mae_pp"] = float(100 * np.mean(single))
    out["single_window_images"] = len(in_series)
    curves = class_curves(tiny, meta, edges)
    out["classes"] = {c: {"names": v["names"], "phi_gt": v["phi_gt"].tolist(), "phi_pred": v["phi_pred"].tolist(),
                          "n": v["n"].tolist()} for c, v in curves.items()}
    out["descriptors"] = {}
    for series, label in TEMPERATURE_SERIES.items():
        classes = [c for c in curves if re.fullmatch(series + r"\d", c)]
        common = np.all([curves[c]["n"] >= 2 for c in classes], axis=0)
        desc = class_descriptors(tiny, meta, groups, edges, classes, common)
        temps = [int(c[-1]) * 100 for c in classes]
        out["descriptors"][series] = {"label": label, "classes": classes, "temperatures": temps,
                                      "window_nm": [10 ** edges[:-1][common].min(), 10 ** edges[1:][common].max()] if common.any() else None,
                                      "desc": desc,
                                      "rho_d50_temp_gt": spearman(temps, [desc[c]["d50_gt"] for c in classes]),
                                      "rho_d50_temp_pred": spearman(temps, [desc[c]["d50_pred"] for c in classes]),
                                      "rho_phi_temp_gt": spearman(temps, [desc[c]["phi_gt"] for c in classes]),
                                      "rho_phi_temp_pred": spearman(temps, [desc[c]["phi_pred"] for c in classes])}
    all_classes = [c for c in curves if len(curves[c]["names"]) >= 4]
    own = {c: curves[c]["n"] >= 2 for c in all_classes}
    phis = {c: (float(np.nansum(np.where(own[c], curves[c]["phi_gt"], 0))), float(np.nansum(np.where(own[c], curves[c]["phi_pred"], 0))),
                median_decade(curves[c]["phi_gt"], edges, own[c]), median_decade(curves[c]["phi_pred"], edges, own[c])) for c in all_classes}
    rng = np.random.default_rng(SEED)
    rho_draws = []
    for _ in range(BOOT):
        g_all = sorted({groups[n] for n in tiny})
        pick = set(rng.choice(g_all, len(g_all), replace=True).tolist())
        counts = defaultdict(int)
        for g in rng.choice(g_all, len(g_all), replace=True):
            counts[g] += 1
        a_, b_ = [], []
        for c in all_classes:
            it = [i for n in curves[c]["names"] for i in [items_of(tiny, meta, [n])[0]] * counts[groups[n]]]
            if not it:
                continue
            g_, n_ = pooled(it, edges, K_MAIN, "psd_gt")
            p_, _ = pooled(it, edges, K_MAIN, "psd_pred")
            ok_ = n_ >= 1
            a_.append(float(np.nansum(np.where(ok_, g_, 0)))); b_.append(float(np.nansum(np.where(ok_, p_, 0))))
        rho_draws.append(spearman(a_, b_))
        _ = pick
    out["class_agreement_ci"] = [float(np.nanpercentile(rho_draws, 2.5)), float(np.nanpercentile(rho_draws, 97.5))]
    out["class_agreement"] = {"classes": all_classes, "values": phis,
                              "rho_phi": spearman([v[0] for v in phis.values()], [v[1] for v in phis.values()]),
                              "rho_d50": spearman([v[2] for v in phis.values()], [v[3] for v in phis.values()])}

    # B. conformal
    out["conformal"] = {}
    for model in MODELS:
        for kind in ("scaled", "absolute"):
            for alpha in ALPHAS:
                iv = conformal(res[model], kind, alpha)
                out["conformal"][f"{model}|{kind}|{alpha}"] = {"summary": summarize_intervals(iv, groups, meta),
                                                               "per_image": iv}
    for eps in (0.01, 0.05):
        iv = conformal(res["TinyNetD-FPN"], "scaled", 0.10, eps)
        out["conformal"][f"TinyNetD-FPN|scaled-eps{eps}|0.1"] = {"summary": summarize_intervals(iv, groups, meta)}
    json.dump(out, open(OUT_JSON, "w"), indent=1, default=float)
    OUT_MD.write_text("\n".join(report(out)) + "\n", encoding="utf-8")
    figures(out, edges)
    print("\n".join(report(out)))


def report(out) -> list[str]:
    L = ["# Phase 10 summary", "", "Model: TinyNetD-FPN seed 0, test images of cv5.", ""]
    L += ["## A. Multiscale pore-size distribution of zoom series", ""]
    for k, rows in out["series"].items():
        gain = [r["span"] - r["best_single_span"] for r in rows]
        dphi = [100 * (r["phi_pred"] - r["phi_gt"]) for r in rows]
        L.append(f"K = {k}: {len(rows)} series; span {np.median([r['span'] for r in rows]):.2f} decades (median) vs "
                 f"{np.median([r['best_single_span'] for r in rows]):.2f} for the best single image (median gain {np.median(gain):.2f}, "
                 f"range {min(gain):.2f} to {max(gain):.2f}); multiscale porosity error {np.mean(np.abs(dphi)):.2f} pp (mean abs), "
                 f"bias {np.mean(dphi):+.2f} pp; W1 {np.nanmedian([r['w1'] for r in rows]):.3f} decades (median)")
    L.append(f"Like for like: the {out['single_window_images']} images of these series, each over its own window, "
             f"err by {out['single_window_mae_pp']:.2f} pp (mean abs).")
    L += ["", "| Series | Images | Magnifications | Span (dec) | Best single (dec) | Porosity label / pred (%) | W1 (dec) | d50 label / pred (nm) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in out["series"][str(K_MAIN)]:
        L.append(f"| {r['group']} | {r['images']} | {int(min(r['mags'])):,}-{int(max(r['mags'])):,} | {r['span']:.1f} | {r['best_single_span']:.1f} | "
                 f"{100 * r['phi_gt']:.1f} / {100 * r['phi_pred']:.1f} | {r['w1']:.3f} | {10 ** r['d50_gt']:.0f} / {10 ** r['d50_pred']:.0f} |")
    L += ["", "## A2. Material classes (precursor code x hundreds digit)", ""]
    ca = out["class_agreement"]
    L.append(f"Classes with >= 4 images: {', '.join(ca['classes'])}. Spearman rho, label vs prediction across classes: "
             f"porosity {ca['rho_phi']:.2f} (95 % CI {out['class_agreement_ci'][0]:.2f} to {out['class_agreement_ci'][1]:.2f}, bootstrap over zoom series), median size {ca['rho_d50']:.2f}.")
    L += ["", "| Class | Porosity label / pred (%) | d50 label / pred (nm) |", "|---|---|---|"]
    for c, v in ca["values"].items():
        L.append(f"| {c} | {100 * v[0]:.1f} / {100 * v[1]:.1f} | {10 ** v[2]:.0f} / {10 ** v[3]:.0f} |")
    for s, d in out["descriptors"].items():
        w = d["window_nm"]
        L += ["", f"### {d['label']}: common window {w[0]:.0f}-{w[1]:.0f} nm" if w else f"### {d['label']}: no common window", "",
              "| Class | Images | Series | Porosity label (95 % CI) | Porosity pred (95 % CI) | d50 label (nm) | d50 pred (nm) |", "|---|---|---|---|---|---|---|"]
        for c in d["classes"]:
            x = d["desc"][c]
            ci = x["ci"]
            L.append(f"| {c} | {x['images']} | {x['series']} | {100 * x['phi_gt']:.1f} ({100 * ci['psd_gt_phi'][0]:.1f}-{100 * ci['psd_gt_phi'][1]:.1f}) | "
                     f"{100 * x['phi_pred']:.1f} ({100 * ci['psd_pred_phi'][0]:.1f}-{100 * ci['psd_pred_phi'][1]:.1f}) | "
                     f"{10 ** x['d50_gt']:.0f} ({10 ** ci['psd_gt_d50'][0]:.0f}-{10 ** ci['psd_gt_d50'][1]:.0f}) | "
                     f"{10 ** x['d50_pred']:.0f} ({10 ** ci['psd_pred_d50'][0]:.0f}-{10 ** ci['psd_pred_d50'][1]:.0f}) |")
        L.append(f"Spearman with the hundreds digit: d50 label {d['rho_d50_temp_gt']:+.2f}, pred {d['rho_d50_temp_pred']:+.2f}; "
                 f"porosity label {d['rho_phi_temp_gt']:+.2f}, pred {d['rho_phi_temp_pred']:+.2f}")
    L += ["", "## B. Conformal porosity intervals (calibrated per fold on validation images)", "",
          "| Model | Score | alpha | Coverage (95 % CI) | Mean width (pp) | Median width (pp) |", "|---|---|---|---|---|---|"]
    for key, v in out["conformal"].items():
        m, kind, a = key.split("|")
        s = v["summary"]
        L.append(f"| {m} | {kind} | {a} | {100 * s['coverage']:.1f} ({100 * s['coverage_ci'][0]:.1f}-{100 * s['coverage_ci'][1]:.1f}) | "
                 f"{s['mean_width_pp']:.1f} | {s['median_width_pp']:.1f} |")
    s = out["conformal"][f"TinyNetD-FPN|scaled|{ALPHAS[0]}"]["summary"]
    L += ["", "Primary (TinyNetD-FPN, scaled, alpha 0.10) by stratum:", "", "| Stratum | n | Coverage | Mean width (pp) |", "|---|---|---|---|"]
    for k, v in s["strata"].items():
        L.append(f"| {k} | {v['n']} | {100 * v['coverage']:.0f} % | {v['mean_width_pp']:.1f} |")
    return L


def subcaption(ax, text):
    """Sub-caption '(a) text' directly below the panel, under its tick labels and axis label."""
    ax.annotate(text, xy=(0.5, 0), xycoords=lambda r, a=ax: a.xaxis.get_tightbbox(r), xytext=(0, -3),
                textcoords="offset points", ha="center", va="top", fontsize=7.5, annotation_clip=False)


def figures(out, edges):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    from src.summarize_phase4 import AQUA, BLUE, DOUBLE_IN, INK, MUTED, ORANGE, elsevier_style
    elsevier_style()
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(exist_ok=True)
    centres = 10 ** ((edges[:-1] + edges[1:]) / 2)

    # Fig. multiscale: (a) windows of the images of the widest zoom series, (b) its merged PSD,
    # (c) span of every series against its magnification ratio, (d) porosity of the material classes
    rows = out["series"][str(K_MAIN)]
    widest = max(rows, key=lambda r: (r["span"], r["images"]))
    meta = metadata()
    groups = json.load(open(PROJECT_ROOT / "splits" / "groups.json"))
    _, res = load_results()
    tiny = res["TinyNetD-FPN"]["test"]
    names = sorted([n for n in tiny if groups[n] == widest["group"]], key=lambda n: meta[n]["mag"])
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE_IN, 2.35), layout="constrained", gridspec_kw={"width_ratios": [1.1, 1.1, 1, 1]})
    ax = axes[0]
    for i, n in enumerate(names):
        ok = window(edges, tiny[n]["floor_nm"], meta[n]["nm"])
        lo, hi = 10 ** edges[:-1][ok].min(), 10 ** edges[1:][ok].max()
        eff = max(lo, EFFECTIVE_D_PX * meta[n]["nm"])
        ax.plot([lo, eff], [i, i], color="#a6cbe3", linewidth=3.2, solid_capstyle="butt",
                label="Nominal only" if i == 0 else None)
        ax.plot([eff, hi], [i, i], color=BLUE, linewidth=3.2, solid_capstyle="butt",
                label="Effective" if i == 0 else None)
    ax.legend(frameon=False, loc="upper right", fontsize=6, handlelength=1.2)
    ax.set_yticks(range(len(names)), [f"\u00d7{meta[n]['mag']:,.0f}" for n in names])
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(plain)
    ax.set_xlabel("Measurable diameter [nm]")
    subcaption(ax, "(a) One image per row")
    ax = axes[1]
    it = items_of(tiny, meta, names)
    gt, n = pooled(it, edges, K_MAIN, "psd_gt")
    pr, _ = pooled(it, edges, K_MAIN, "psd_pred")
    ok = n > 0
    ax.step(centres[ok], 100 * gt[ok], where="mid", color=INK, linewidth=1.2, label="Label masks")
    ax.step(centres[ok], 100 * pr[ok], where="mid", color=BLUE, linewidth=1.0, label="TinyNetD-FPN")
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(plain)
    ax.set_xlabel("Local pore diameter [nm]")
    ax.set_ylabel("Area fraction per 0.1 decade [%]")
    subcaption(ax, "(b) Merged distribution")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    ax = axes[2]
    ratio = [math.log10(max(r["mags"]) / min(r["mags"])) for r in rows]
    ax.scatter(ratio, [r["span"] for r in rows], s=14, color=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
    xx = np.linspace(0, max(ratio) + 0.1, 10)
    ax.plot(xx, math.log10(H / 8) + xx, color="#9a9a9a", linewidth=0.8, linestyle="--", label="log$_{10}$(H/8) + log$_{10}$(M$_{max}$/M$_{min}$)")
    ax.axhline(math.log10(H / 8), color="#9a9a9a", linewidth=0.6, linestyle=":")
    ax.set_xlabel("log$_{10}$ magnification ratio")
    ax.set_ylabel("Measurable range [decades]")
    subcaption(ax, "(c) 28 zoom series")
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    ax = axes[3]
    ca = out["class_agreement"]
    v = ca["values"]
    xs, ys = [100 * v[c][0] for c in ca["classes"]], [100 * v[c][1] for c in ca["classes"]]
    top = max(xs + ys) * 1.1
    ax.plot([0, top], [0, top], color="#bdbdbd", linewidth=0.8)
    ax.scatter(xs, ys, s=14, color=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
    for c, x_, y_ in zip(ca["classes"], xs, ys):
        ax.annotate(c, (x_, y_), xytext=(3, 1), textcoords="offset points", fontsize=6)
    ax.set_xlim(0, top); ax.set_ylim(0, top)
    ax.set_xlabel("Label pore fraction [%]")
    ax.set_ylabel("TinyNetD-FPN pore fraction [%]")
    subcaption(ax, "(d) Material classes")
    ax.text(0.97, 0.05, f"Spearman \u03c1 = {ca['rho_phi']:.2f}", transform=ax.transAxes, ha="right", fontsize=6.5)
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(fig_dir / "phase10_multiscale.png", dpi=600)
    fig.savefig(fig_dir / "phase10_multiscale.pdf")
    plt.close(fig)

    # Fig. conformal: group-aware intervals (src/measurement_analysis.py) against the label pore fraction,
    # and coverage by stratum
    from src.measurement_analysis import group_conformal
    iv = group_conformal(tiny, "scaled", ALPHAS[0])
    rows = sorted(iv.values(), key=lambda r: r["p_hat"])
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 2.5), layout="constrained", gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    x = np.arange(len(rows))
    ax.vlines(x, [100 * r["lo"] for r in rows], [100 * r["hi"] for r in rows], color=BLUE, alpha=0.45, linewidth=1.0)
    ax.scatter(x, [100 * r["p_hat"] for r in rows], s=5, color=BLUE, label="Prediction with 90 % interval")
    miss = [i for i, r in enumerate(rows) if not r["covered"]]
    ax.scatter(x, [100 * r["p"] for r in rows], s=6, marker="x", color=INK, linewidth=0.6, label="Label")
    ax.scatter(miss, [100 * rows[i]["p"] for i in miss], s=22, facecolor="none", edgecolor=ORANGE, linewidth=0.9, label="Label outside interval")
    ax.set_xlabel("Test images, sorted by predicted pore fraction")
    ax.set_ylabel("Areal pore fraction [%]")
    subcaption(ax, "(a) 127 test images, 90 % intervals")
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1]
    st = summarize_intervals(iv, groups, meta)["strata"]
    labels = list(st)
    ax.barh(range(len(labels)), [100 * st[k]["coverage"] for k in labels], color=BLUE, height=0.6)
    ax.axvline(90, color=INK, linewidth=0.7, linestyle="--")
    pretty = {"mag 0-2000": "\u00d7 < 2k", "mag 2000-10000": "\u00d72k\u201310k", "mag 10000-50000": "\u00d710k\u201350k",
              "mag 50000-inf": "\u00d7 \u2265 50k", "porosity low": "Pore fraction, low third", "porosity mid": "Pore fraction, middle third",
              "porosity high": "Pore fraction, high third"}
    ax.set_yticks(range(len(labels)), [f"{pretty.get(k, k)} (n = {st[k]['n']})" for k in labels])
    ax.invert_yaxis()
    ax.set_xlim(50, 100)
    ax.set_xlabel("Coverage [%]")
    subcaption(ax, "(b) Coverage by stratum")
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.savefig(fig_dir / "phase10_conformal.png", dpi=600)
    fig.savefig(fig_dir / "phase10_conformal.pdf")
    plt.close(fig)
    _ = (AQUA, MUTED)


if __name__ == "__main__":
    main()
