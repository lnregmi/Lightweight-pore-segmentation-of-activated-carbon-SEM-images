"""Synthetic validation of the multiscale pore-size distribution (Eq. 6 of the article).

A stationary field of non-overlapping circular pores spans 2.5 nm to 20 um. Because the local
thickness of an isolated disk equals its diameter, the true area fraction per 0.1-decade bin of local
thickness is the area fraction of the disks whose diameter falls in that bin. Virtual SEM images of
the field are rendered at the pixel sizes of the dataset (s = 127 mm / (1280 M)), measured with the
pipeline of the article (resolvability floor, local thickness) and merged by Eq. (6).

Experiments (each over N_REP independent fields):
  nested       zoom series of 7 magnifications (x1,300 to x90,000) about one centre (overlapping fields)
  independent  the same magnifications at independent positions (no overlap)
  effective    nested series with the effective detection floor of the networks (components below
               100 px removed, as no network detected them) instead of the theoretical floor
and the window constant kappa = 2, 4, 8.

Outputs results/multiscale_validation.json and results/figures/multiscale_validation.{png,pdf}.
Usage:  python -m src.multiscale_validation [--reps 6]
"""

import argparse
import json
import math

import numpy as np

from src.data import PROJECT_ROOT
from src.phase10 import pooled, window
from src.pores import keep_components, local_thickness

H, W = 896, 1280
L_F = 127e6                       # field width at x1 [nm]
EDGES = np.round(np.arange(-0.5, 4.81, 0.1), 2)   # bins of log10 local thickness [nm], as in Phase 4
MAGS = (1300, 4500, 9000, 20000, 35000, 70000, 90000)   # the widest zoom series of the dataset
D_MIN, D_MAX = 10 ** 0.4, 10 ** 4.3                     # pore diameters of the field [nm]
EFFECTIVE_MIN_AREA = 100                                 # px; smallest component which the networks detect
OUT = PROJECT_ROOT / "results" / "multiscale_validation.json"


def target_fraction(edges=EDGES) -> np.ndarray:
    """Target area fraction per bin: macropore mode at 1 um (13 %) and mesopore mode at 40 nm (2 %)."""
    c = (edges[:-1] + edges[1:]) / 2
    g = lambda mu, sd: np.exp(-0.5 * ((c - mu) / sd) ** 2)
    a = 0.13 * g(3.0, 0.45) / g(3.0, 0.45).sum() + 0.02 * g(1.6, 0.30) / g(1.6, 0.30).sum()
    inside = (edges[:-1] >= math.log10(D_MIN) - 1e-9) & (edges[1:] <= math.log10(D_MAX) + 1e-9)
    return np.where(inside, a, 0.0)


class Field:
    """Lazy, deterministic hard-core disk field. Bin c holds disks with log10 d uniform in the bin,
    placed by a Poisson process per square tile of side 16 d_max(c); a candidate is rejected if it
    overlaps a disk of a larger bin or an earlier disk of its own tile."""

    def __init__(self, seed: int, edges=EDGES):
        self.seed, self.edges = seed, edges
        self.frac = target_fraction(edges)
        self.bins = [b for b in np.flatnonzero(self.frac > 0)][::-1]    # largest first
        self.cache = {}

    def tile_side(self, b):
        return 16 * 10 ** self.edges[b + 1]

    def lam(self, b):
        lo, hi = 10 ** (2 * self.edges[b]), 10 ** (2 * self.edges[b + 1])
        mean_d2 = (hi - lo) / (2 * math.log(10) * (self.edges[b + 1] - self.edges[b]))   # E[d^2], log-uniform d
        return self.frac[b] / (math.pi / 4 * mean_d2)

    def tile(self, b, tx, ty):
        key = (b, tx, ty)
        if key in self.cache:
            return self.cache[key]
        rng = np.random.default_rng([self.seed, b, tx + 10**7, ty + 10**7])
        t = self.tile_side(b)
        n = rng.poisson(self.lam(b) * t * t)
        x = (tx + rng.random(n)) * t
        y = (ty + rng.random(n)) * t
        d = 10 ** rng.uniform(self.edges[b], self.edges[b + 1], n)
        big = self.larger(b, x.min() - t if n else 0, x.max() + t if n else 0,
                          y.min() - t if n else 0, y.max() + t if n else 0) if n else np.zeros((0, 3))
        keep = []
        for i in range(n):
            if len(big) and np.any((big[:, 0] - x[i]) ** 2 + (big[:, 1] - y[i]) ** 2 < ((big[:, 2] + d[i]) / 2) ** 2):
                continue
            if keep:
                k = np.array(keep)
                if np.any((x[k] - x[i]) ** 2 + (y[k] - y[i]) ** 2 < ((d[k] + d[i]) / 2) ** 2):
                    continue
            keep.append(i)
        out = np.stack([x[keep], y[keep], d[keep]], axis=1) if keep else np.zeros((0, 3))
        self.cache[key] = out
        return out

    def disks(self, b, x0, x1, y0, y1):
        t = self.tile_side(b)
        parts = [self.tile(b, tx, ty) for tx in range(math.floor(x0 / t), math.floor(x1 / t) + 1)
                 for ty in range(math.floor(y0 / t), math.floor(y1 / t) + 1)]
        return np.concatenate(parts) if parts else np.zeros((0, 3))

    def larger(self, b, x0, x1, y0, y1):
        parts = []
        for c in self.bins:
            if c <= b:
                break
            dmax = 10 ** self.edges[c + 1]
            parts.append(self.disks(c, x0 - dmax, x1 + dmax, y0 - dmax, y1 + dmax))
        return np.concatenate(parts) if parts else np.zeros((0, 3))

    def render(self, cx, cy, s):
        """Binary image of H x W pixels of size s [nm] centred at (cx, cy); a pixel is pore if its centre
        lies in a disk. Disks are hard-core, so the disks below the resolvability floor (which the pipeline
        removes) touch no larger disk and are not rendered."""
        x0, y0 = cx - W * s / 2, cy - H * s / 2
        img = np.zeros((H, W), bool)
        for b in self.bins:
            if 10 ** self.edges[b + 1] < 2 * max(s, 1.0):   # below the resolvability floor: removed anyway
                continue
            dsk = self.disks(b, x0 - D_MAX, x0 + W * s + D_MAX, y0 - D_MAX, y0 + H * s + D_MAX)
            for x, y, d in dsk:
                r = d / 2 / s
                px, py = (x - x0) / s - 0.5, (y - y0) / s - 0.5
                i0, i1 = max(int(math.floor(py - r)), 0), min(int(math.ceil(py + r)) + 1, H)
                j0, j1 = max(int(math.floor(px - r)), 0), min(int(math.ceil(px + r)) + 1, W)
                if i0 >= i1 or j0 >= j1:
                    continue
                yy, xx = np.ogrid[i0:i1, j0:j1]
                img[i0:i1, j0:j1] |= (yy - py) ** 2 + (xx - px) ** 2 <= r * r
        return img

    def truth(self, area_side=None) -> np.ndarray:
        """Realized area fraction per bin (after rejection), from a square of 400 tiles per bin."""
        out = np.zeros(len(self.edges) - 1)
        for b in self.bins:
            t = self.tile_side(b)
            disks = self.disks(b, 1e9, 1e9 + 19.5 * t, 1e9, 1e9 + 19.5 * t)
            n_tiles = len(range(math.floor(1e9 / t), math.floor((1e9 + 19.5 * t) / t) + 1)) ** 2
            out[b] = (math.pi / 4 * (disks[:, 2] ** 2)).sum() / (n_tiles * t * t)
        return out


def measure(img, s, effective=False):
    """Pipeline of the article: resolvability floor (and optionally the effective floor), local thickness,
    pixel counts per bin of log10 local thickness [nm]."""
    kept = keep_components(img, s, min_area=EFFECTIVE_MIN_AREA if effective else 0)
    th = local_thickness(kept)
    v = th[kept]
    counts, _ = np.histogram(np.log10(v * s), bins=EDGES) if v.size else (np.zeros(len(EDGES) - 1), None)
    return counts.astype(float)


def pixel_size(m):
    return L_F / (W * m)


def run(reps, kappas=(2.0, 4.0, 8.0)):
    res = {"edges": EDGES.tolist(), "mags": list(MAGS), "target": target_fraction().tolist(), "reps": []}
    for rep in reps:
        part = OUT.parent / "multiscale_validation_parts" / f"field{rep}.json"
        if part.exists():
            res["reps"].append(json.load(open(part)))
            continue
        f = Field(seed=rep)
        truth = f.truth()
        rng = np.random.default_rng(1000 + rep)
        centre = (5e6 + rng.random() * 1e6, 5e6 + rng.random() * 1e6)
        cases = {"nested": [], "independent": [], "effective": []}
        for i, m in enumerate(MAGS):
            s = pixel_size(m)
            img = f.render(*centre, s)
            for case, eff in (("nested", False), ("effective", True)):
                cases[case].append({"nm": s, "floor_nm": 2 * max(s, 1.0), "psd_gt": measure(img, s, eff)})
            far = (centre[0] + (i + 1) * 2.1e5, centre[1] - (i + 1) * 1.7e5)   # disjoint fields
            cases["independent"].append({"nm": s, "floor_nm": 2 * max(s, 1.0), "psd_gt": measure(f.render(*far, s), s)})
        rep_out = {"truth": truth.tolist(), "cases": {}}
        for case, items in cases.items():
            for k in kappas:
                phi, n = pooled(items, EDGES, k, "psd_gt")
                singles = []
                for it in items:
                    ok = window(EDGES, it["floor_nm"], it["nm"], k)
                    est = np.where(ok, it["psd_gt"] / (H * W), np.nan)
                    singles.append(est.tolist())
                rep_out["cases"][f"{case}|{k}"] = {"phi": np.nan_to_num(phi, nan=-1).tolist(), "n": n.tolist(),
                                                   "singles": [[x if x == x else -1 for x in sgl] for sgl in singles]}
        res["reps"].append(rep_out)
        part.parent.mkdir(parents=True, exist_ok=True)
        json.dump(rep_out, open(part, "w"))
        print(f"field {rep}: truth porosity {truth.sum():.3f}", flush=True)
    return res


def metrics(res, case, k):
    edges = np.asarray(res["edges"])
    out = []
    for r in res["reps"]:
        truth = np.asarray(r["truth"])
        c = r["cases"][f"{case}|{k}"]
        phi, n = np.asarray(c["phi"]), np.asarray(c["n"])
        cov = n > 0
        est, tru = phi[cov].sum(), truth[cov].sum()
        a, b = np.where(cov, phi, 0), np.where(cov, truth, 0)
        w1 = float(np.sum(np.abs(np.cumsum(a / a.sum()) - np.cumsum(b / b.sum()))[:-1] * np.diff(edges)[:-1]))
        sing = []
        for sgl in c["singles"]:
            s = np.asarray(sgl)
            ok = s >= 0
            if ok.any():
                sing.append(abs(s[ok].sum() - truth[ok].sum()) / truth[ok].sum())
        # relative error per half decade (5 bins of 0.1 decade), where all 5 bins are covered
        nc = (len(truth) // 5) * 5
        cov5 = cov[:nc].reshape(-1, 5).all(axis=1)
        p5, t5 = a[:nc].reshape(-1, 5).sum(axis=1), b[:nc].reshape(-1, 5).sum(axis=1)
        rel_bin = np.where(cov5 & (t5 > 1e-4), (p5 - t5) / np.maximum(t5, 1e-12), np.nan)
        out.append({"span": float(np.diff(edges)[cov].sum()), "rel_err": (est - tru) / tru, "w1": w1,
                    "single_rel_err": float(np.mean(sing)), "rel_bin": rel_bin.tolist()})
    return out


def restrict_effective(res, kappas=(2.0, 4.0, 8.0)):
    """Add the case 'effwindow': the effective-floor counts merged over the effective window only (lower
    end at the equivalent diameter of EFFECTIVE_MIN_AREA px), from the per-image estimates."""
    edges = np.asarray(res["edges"])
    d_eff = 2 * math.sqrt(EFFECTIVE_MIN_AREA / math.pi)
    for r in res["reps"]:
        for k in kappas:
            c = r["cases"][f"effective|{k}"]
            num, den, n = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1), np.zeros(len(edges) - 1, int)
            singles = []
            for m, sgl in zip(res["mags"], c["singles"]):
                sp = pixel_size(m)
                est = np.asarray(sgl, float)
                ok = (est >= 0) & (edges[:-1] >= math.log10(d_eff * sp) - 1e-9)
                num[ok] += est[ok] * sp * sp
                den[ok] += sp * sp
                n[ok] += 1
                singles.append(np.where(ok, est, -1).tolist())
            phi = np.where(den > 0, num / np.maximum(den, 1e-30), -1)
            r["cases"][f"effwindow|{k}"] = {"phi": phi.tolist(), "n": n.tolist(), "singles": singles}
    return res


def summarize(res):
    res = restrict_effective(res)
    S = {}
    for key in res["reps"][0]["cases"]:
        case, k = key.split("|")
        m = metrics(res, case, float(k))
        S[key] = {"span": float(np.mean([x["span"] for x in m])),
                  "abs_rel_err_mean": float(np.mean([abs(x["rel_err"]) for x in m])),
                  "rel_err_mean": float(np.mean([x["rel_err"] for x in m])),
                  "rel_err_sd": float(np.std([x["rel_err"] for x in m], ddof=1)) if len(m) > 1 else 0.0,
                  "w1_mean": float(np.mean([x["w1"] for x in m])),
                  "single_abs_rel_err_mean": float(np.mean([x["single_rel_err"] for x in m])),
                  "rel_bin_mean": np.nanmean(np.array([x["rel_bin"] for x in m]), axis=0).tolist(),
                  "rel_bin_sd": np.nanstd(np.array([x["rel_bin"] for x in m]), axis=0, ddof=1).tolist()}
    return S


def figure(res, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    from src.summarize_phase4 import BLUE, DOUBLE_IN, INK, ORANGE, elsevier_style
    elsevier_style()
    edges = np.asarray(res["edges"])
    centres = 10 ** ((edges[:-1] + edges[1:]) / 2)
    r0 = res["reps"][0]
    truth = np.asarray(r0["truth"])
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_IN, 2.45), layout="constrained", gridspec_kw={"width_ratios": [1.1, 1, 1.15]})
    plain = FuncFormatter(lambda v, _: f"{v:g}")

    def cap(ax, t):
        ax.annotate(t, xy=(0.5, 0), xycoords=lambda r, a=ax: a.xaxis.get_tightbbox(r), xytext=(0, -3),
                    textcoords="offset points", ha="center", va="top", fontsize=7.5, annotation_clip=False)

    ax = axes[0]
    ok = truth > 0
    ax.step(centres[ok], 100 * truth[ok], where="mid", color=INK, linewidth=1.4, label="Ground truth")
    for case, color, ls, lab in (("nested", BLUE, "-", "Nominal window, resolvability floor"),
                                 ("effwindow", ORANGE, "--", "Effective window, 100 px floor")):
        c = r0["cases"][f"{case}|4.0"]
        phi = np.asarray(c["phi"]); n = np.asarray(c["n"])
        m = n > 0
        ax.step(centres[m], 100 * phi[m], where="mid", color=color, linewidth=1.0, linestyle=ls, label=lab)
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(plain)
    ax.set_xlabel("Local pore diameter [nm]")
    ax.set_ylabel("Area fraction per 0.1 decade [%]")
    ax.legend(frameon=False, fontsize=6.3, loc="upper left")
    cap(ax, "(a) One synthetic field")
    ax = axes[1]
    for case, color, ls, lab in (("nested", BLUE, "-", "Nominal window"), ("effwindow", ORANGE, "--", "Effective window")):
        rb = np.asarray(S[f"{case}|4.0"]["rel_bin_mean"])
        sd = np.asarray(S[f"{case}|4.0"]["rel_bin_sd"])
        c5 = 10 ** (edges[:len(rb) * 5:5] + 0.25)
        m = ~np.isnan(rb)
        ax.errorbar(c5[m] * (1.06 if case == "effwindow" else 1 / 1.06), 100 * rb[m], yerr=100 * sd[m], color=color,
                    linestyle=ls, linewidth=1.1, marker="o", markersize=2.5, capsize=1.5, elinewidth=0.6, label=lab)
    ax.axhline(0, color=INK, linewidth=0.6)
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(plain)
    ax.set_ylim(-60, 60)
    ax.set_xlabel("Local pore diameter [nm]")
    ax.set_ylabel("Relative error per half decade [%]")
    ax.legend(frameon=False, fontsize=6.3, loc="lower left")
    cap(ax, f"(b) Mean and SD over {len(res['reps'])} fields")
    ax = axes[2]
    labels, vals, errs = [], [], []
    for key, lab in (("nested|4.0", "Zoom series (overlapping)"), ("independent|4.0", "Independent fields"),
                     ("nested|2.0", "Zoom series, $\\kappa$ = 2"), ("nested|8.0", "Zoom series, $\\kappa$ = 8"),
                     ("effective|4.0", "100 px floor, nominal window"), ("effwindow|4.0", "100 px floor, effective window")):
        labels.append(lab); vals.append(100 * S[key]["rel_err_mean"]); errs.append(100 * S[key]["rel_err_sd"])
    y = np.arange(len(labels))
    ax.barh(y, vals, xerr=errs, color=[BLUE, BLUE, BLUE, BLUE, ORANGE, ORANGE], height=0.6, capsize=2,
            error_kw={"linewidth": 0.7})
    ax.axvline(0, color=INK, linewidth=0.6)
    ax.set_yticks(y, labels, fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlabel("Error of merged pore fraction [%]")
    cap(ax, "(c) Merged pore fraction")
    for a in axes:
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    d = PROJECT_ROOT / "results" / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / "multiscale_validation.pdf")
    fig.savefig(d / "multiscale_validation.png", dpi=600)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--only", type=int, nargs="*", help="compute only these fields (for parallel runs)")
    args = ap.parse_args()
    if args.only:
        run(args.only)
        return
    res = run(range(args.reps))
    S = summarize(res)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": S, "raw": res}, open(OUT, "w"))
    for k, v in S.items():
        print(f"{k:16s} span {v['span']:.2f} dec | window porosity error {100 * v['rel_err_mean']:+.1f} % "
              f"(SD {100 * v['rel_err_sd']:.1f}) | |err| {100 * v['abs_rel_err_mean']:.1f} % | W1 {v['w1_mean']:.3f} "
              f"| single images |err| {100 * v['single_abs_rel_err_mean']:.1f} %")
    figure(restrict_effective(res), S)


if __name__ == "__main__":
    main()
