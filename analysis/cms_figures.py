"""All data figures of the manuscript in one style (Elsevier widths: 90 mm single, 190 mm double column).
Inputs: the repo's results/ files and analysis/*.json. Usage: python cms_figures.py <repo> <analysis dir> <out dir>"""
import csv
import json
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO, AN, OUT = sys.argv[1:4]
A = json.load(open(f"{AN}/new_analyses.json"))
P = json.load(open(f"{AN}/arch_profile.json"))
M = json.load(open(f"{AN}/math_checks.json"))
MET = json.load(open(f"{REPO}/results/phase4_metrology.json"))

MM = 1 / 25.4
# Elsevier artwork: figures made at final print size so that 7-8 pt text prints at 7-8 pt.
# elsarticle 5p: column 252 pt = 88.9 mm (Elsevier single column 90 mm); text 522 pt = 184 mm (double column 190 mm).
SINGLE, DOUBLE = 88.9 * MM, 184 * MM
# Okabe-Ito colours (colour-blind safe, validated with the dataviz palette checker); one colour per entity in every figure:
TINY = "#0072B2"   # TinyNetD-FPN and the lightweight networks of this study
HEAVY = "#D55E00"  # FPN-R50 and the other heavy networks trained with the recipe of this study
BENCH = "#009E73"  # benchmark networks of Pokharel et al. (published pipeline)
BLUE, ORANGE, AQUA = TINY, HEAVY, BENCH
INK, MUTED, GRID, LIGHT = "#000000", "#4d4d4d", "#e3e3e3", "#bdbdbd"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "TeX Gyre Heros"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.5, "lines.linewidth": 1.0,
    "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
    "legend.handlelength": 1.4, "legend.columnspacing": 1.2,
    "savefig.dpi": 1000, "savefig.bbox": "standard", "figure.dpi": 150})


from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
BOX = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9)
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def neg(x):
    """Typographic minus sign for numbers written into figures."""
    return x.replace("-", "\u2212")


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def tag(ax, letter, text=""):
    """Sub-caption '(a) text' directly below the panel, under its tick labels and axis label."""
    ax.annotate(f"({letter}) {text}".strip(), xy=(0.5, 0), xycoords=lambda r, a=ax: a.xaxis.get_tightbbox(r),
                xytext=(0, -3), textcoords="offset points", ha="center", va="top", fontsize=7.5, color=INK,
                annotation_clip=False)


def save(fig, name):
    fig.set_size_inches(fig.get_size_inches()[0], fig.get_size_inches()[1])
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.png", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ Fig. protocol: waterfall
steps = [("Published split,\npublished metric", 64.17, None), ("Native\nmetric", 2.26, "+"), ("Leak-free\nfolds", -6.13, "-"),
         ("Unified\nrecipe", 5.17, "+")]
fig, ax = plt.subplots(figsize=(SINGLE, 2.3), layout="constrained")
level = 0
for i, (lab, v, kind) in enumerate(steps):
    if kind is None:
        ax.bar(i, v, color=LIGHT, width=0.6, edgecolor="white", linewidth=1)
        ax.text(i, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        level = v
    else:
        bottom = level if v > 0 else level + v
        ax.bar(i, abs(v), bottom=bottom, color=BENCH if v > 0 else "white", hatch=None if v > 0 else "////", width=0.6, edgecolor=BENCH, linewidth=0.6)
        ax.text(i, max(level, level + v) + 0.4, neg(f"{v:+.1f}"), ha="center", va="bottom", fontsize=7, color=INK)
        ax.plot([i - 1 + 0.3, i - 0.3], [level, level], color=MUTED, linewidth=0.6)
        level += v
ax.bar(len(steps), level, color=LIGHT, width=0.6, edgecolor="white", linewidth=1)
ax.text(len(steps), level + 0.4, f"{level:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
ax.plot([len(steps) - 1 + 0.3, len(steps) - 0.3], [level, level], color=MUTED, linewidth=0.6)
ax.axhline(68.68, color=AQUA, linewidth=0.9, linestyle="--")
ax.text(-0.35, 68.68 + 0.3, "Reported by Pokharel et al.: 68.68", fontsize=7, color=INK, va="bottom")
ax.set_xticks(range(len(steps) + 1), [s[0] for s in steps] + ["Leak-free,\nunified"], fontsize=7)
ax.set_ylim(55, 71)
ax.set_ylabel("Dice [%]")
style(ax)
save(fig, "fig_protocol_waterfall")

# ------------------------------------------------------------------ Fig. accuracy-cost
lines = open(f"{REPO}/results/phase2_summary.md", encoding="utf-8").read().splitlines()
s = next(i for i, l in enumerate(lines) if l.startswith("| Model | Family |"))
rows = []
for l in lines[s + 2:]:
    if not l.startswith("|"):
        break
    c = [x.strip() for x in l.strip("|").split("|")]
    rows.append({"name": c[0], "family": c[1], "params": float(c[2]), "cpu": float(c[4].split("/")[0].replace(",", "")),
                 "dice": float(c[6].split("±")[0])})
s = next(i for i, l in enumerate(lines) if l.startswith("| Method | Dice |"))
classical = []
for l in lines[s + 2:]:
    if not l.startswith("|"):
        break
    c = [x.strip() for x in l.strip("|").split("|")]
    classical.append({"name": c[0], "dice": float(c[1].split("±")[0]), "cpu": float(re.sub(r"[^0-9.]", "", c[3].split("(")[0]))})
published = [("FPN-R50", 26.12, 173, 60.0), ("DeepLabV3+-R50", 26.68, 184, 60.5), ("U-Net-R50", 32.52, 213, 60.4), ("MONAI U-Net", 1.63, 22, 56.7)]
HEAVY_NETS = {"FPN-R50", "DeepLabV3Plus-R50", "UNet-R50", "MONAI-UNet"}
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.75), layout="constrained")
for ax, key, xlabel in ((axes[0], "params", "Parameters [M]"), (axes[1], "cpu", "CPU time per image, one thread [ms]")):
    light = [r for r in rows if r["name"] not in HEAVY_NETS]
    heavy = [r for r in rows if r["name"] in HEAVY_NETS]
    lowres = [r for r in light if "@" in r["name"]]
    native = [r for r in light if "@" not in r["name"]]
    ax.scatter([r[key] for r in native], [r["dice"] for r in native], s=16, color=BLUE, edgecolor="white", linewidth=0.5,
               label="Lightweight networks", zorder=3)
    ax.scatter([r[key] for r in lowres], [r["dice"] for r in lowres], s=16, facecolor="white", edgecolor=BLUE, linewidth=0.8,
               label="Lightweight, ½ or ¼ input", zorder=3)
    ax.scatter([r[key] for r in heavy], [r["dice"] for r in heavy], s=22, marker="s", color=ORANGE, edgecolor="white",
               linewidth=0.5, label="Heavy networks", zorder=3)
    ax.scatter([p[1] if key == "params" else p[2] for p in published], [p[3] for p in published], s=24, marker="D",
               color=AQUA, edgecolor="white", linewidth=0.5, label="Benchmark (Pokharel et al.)", zorder=3)
    if key == "cpu":
        ax.scatter([c["cpu"] for c in classical], [c["dice"] for c in classical], s=22, marker="X", color=MUTED,
                   label="Classical methods", zorder=3)
    pts = sorted(((r[key], r["dice"]) for r in rows), key=lambda t: t[0])
    front, best = [], -1
    for x, y in pts:
        if y > best:
            front.append((x, y)); best = y
    ax.step([f[0] for f in front], [f[1] for f in front], where="post", color=MUTED, linewidth=0.7, linestyle="--", zorder=2,
            label="Pareto front")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.set_xlabel(xlabel)
    style(ax, grid="both")
    tiny = next(r for r in rows if r["name"] == "TinyNetD-FPN")
    fpn = next(r for r in rows if r["name"] == "FPN-R50")
    best = next(r for r in rows if r["name"] == "MobileNetV3L-FPN256")
    ax.scatter([tiny[key]], [tiny["dice"]], s=46, facecolor="none", edgecolor=INK, linewidth=1.0, zorder=4)
    for r, off in ((tiny, (-40, 16) if key == "params" else (-38, -22)), (fpn, (-10, 14)), (best, (-30, 14))):
        ax.annotate(r["name"], (r[key], r["dice"]), xytext=off, textcoords="offset points", fontsize=7, ha="center",
                    color=INK, arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.5, shrinkA=0, shrinkB=3))
axes[0].set_ylabel("Dice [%]")
axes[0].set_ylim(50, 72); axes[1].set_ylim(26, 72)
tag(axes[0], "a", "Dice against parameters"); tag(axes[1], "b", "Dice against CPU time")
h1, l1 = axes[1].get_legend_handles_labels()
fig.legend(h1, l1, loc="outside upper center", ncol=6, frameon=False)
save(fig, "fig_accuracy_cost")

# ------------------------------------------------------------------ Fig. published pipeline, six indicators
PUB = ["DeepLabV3Plus-R50", "FPN-R50", "UNet-R50", "MONAI-UNet"]
LAB = {"DeepLabV3Plus-R50": "DeepLabV3+", "FPN-R50": "FPN", "UNet-R50": "U-Net", "MONAI-UNet": "MONAI U-Net"}
panels = [("dice", "Dice [points]", 1), ("iou", "IoU [points]", 1), ("boundary_f1", "Boundary F1 [points]", 1),
          ("pore_f1_raw", "Pore F1, unfiltered [points]", 1), ("porosity_err_pp", "Pore-fraction error [pp]", -1),
          ("psd_w1", r"$\mathcal{W}_1$ [decades]", -1)]
fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 3.6), sharey=True, layout="constrained")
for k, (ax, (key, title, sign)) in enumerate(zip(axes.flat, panels)):
    for i, m in enumerate(PUB):
        t = A["A"][key][m]
        lo, hi = t["ci"]
        better = (lo > 0) if sign > 0 else (hi < 0)
        worse = (hi < 0) if sign > 0 else (lo > 0)
        sig = better or worse
        ax.plot([lo, hi], [i, i], color=TINY, linewidth=1.4, solid_capstyle="butt")
        ax.plot(t["diff"], i, "o", markersize=4.5, markerfacecolor=TINY if sig else "white", markeredgecolor=TINY,
                markeredgewidth=1.0)
    ax.axvline(0, color=INK, linewidth=0.6)

    ax.set_yticks(range(4), [LAB[m] for m in PUB])
    ax.invert_yaxis()
    style(ax, grid="x")
    ax.set_xlabel("TinyNetD-FPN − benchmark network")
    tag(ax, "abcdef"[k], title + (" \u2191" if sign > 0 else " \u2193"))
from matplotlib.lines import Line2D  # noqa: E402
handles = [Line2D([], [], color=TINY, marker="o", markerfacecolor=TINY, linewidth=1.4, label="95 % interval excludes 0"),
           Line2D([], [], color=TINY, marker="o", markerfacecolor="white", linewidth=1.4, label="95 % interval includes 0"),
           Line2D([], [], linestyle="none", label="\u2191 higher is better, \u2193 lower is better")]
fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
save(fig, "fig_published_metrics")

# ------------------------------------------------------------------ Fig. strata: paired differences
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), sharey=True, gridspec_kw={"width_ratios": [4, 3]}, layout="constrained")
for k, (ax, (kind, xlabel)) in enumerate(zip(axes, (("magnification", "Magnification band"), ("pore_fraction", "Pore fraction of the label mask")))):
    strata = list(A["C"][kind])
    x = np.arange(len(strata))
    for j, (ref, label, color, marker) in enumerate((("vs_fpn_r50", "TinyNetD-FPN − FPN-R50", ORANGE, "s"),
                                                       ("vs_published_deeplab", "TinyNetD-FPN − benchmark DeepLabV3+", AQUA, "D"))):
        d = [A["C"][kind][s][ref]["diff"] for s in strata]
        lo = [A["C"][kind][s][ref]["ci"][0] for s in strata]
        hi = [A["C"][kind][s][ref]["ci"][1] for s in strata]
        xx = x + (j - 0.5) * 0.22
        ax.vlines(xx, lo, hi, color=color, linewidth=1.6)
        ax.plot(xx, d, marker, color=color, markersize=4.5, markeredgecolor="white", markeredgewidth=0.8, linestyle="none",
                label=label if k == 0 else None)
    ax.axhline(0, color=INK, linewidth=0.6)
    def stratum(name, kind):
        x = "\u00d7" if kind == "magnification" else ""
        name = name.replace(" ", "").replace("-", "\u2013")
        if name.startswith(">="):
            return ("\u2265 " + x + name[2:]).replace("%", " %")
        if name.startswith("<"):
            return ("< " + x + name[1:]).replace("%", " %")
        return (x + name).replace("%", " %")
    ax.set_xticks(x, [stratum(s, kind) + f"\nn = {A['C'][kind][s]['images']}" for s in strata])
    ax.set_xlabel(xlabel)
    style(ax)
    tag(ax, "ab"[k], ("By magnification band", "By pore fraction of the label mask")[k])
axes[0].set_ylabel("Paired Dice difference [points]")
fig.legend(loc="outside upper center", ncol=2, frameon=False)
save(fig, "fig_strata")

# ------------------------------------------------------------------ Fig. cost model
names = ["TinyNetD-FPN", "MobileNetV3L-FPN256", "FPN-R50"]
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.4), gridspec_kw={"width_ratios": [2, 3]}, layout="constrained")
ax = axes[0]
meas = [M["cost"][n]["decoder_measured_gflops"] for n in names]
pred = [M["cost"][n]["decoder_predicted_gflops"] for n in names]
ax.plot([1, 200], [1, 200], color=LIGHT, linewidth=0.8)
ax.scatter(meas, pred, s=24, c=[TINY, TINY, HEAVY], edgecolor="white", linewidth=0.6, zorder=3)
for n, xm, yp, off in zip(names, meas, pred, ((8, -14), (-50, -36), (-70, 8))):
    ax.annotate(f"{n}: {xm:.2f}", (xm, yp), xytext=off, textcoords="offset points", fontsize=7, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.5, shrinkB=3))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(2, 200); ax.set_ylim(2, 200)
ax.xaxis.set_major_formatter(PLAIN); ax.yaxis.set_major_formatter(PLAIN)
ax.set_xlabel("Measured decoder FLOPs [GFLOPs]")
ax.set_ylabel("Closed-form decoder FLOPs [GFLOPs]")
style(ax, grid="both")
tag(ax, "a", "Decoder FLOPs: formula against measurement")
ax = axes[1]
measures = [("enc_param_frac", "Parameters"), ("enc_flop_frac", "FLOPs"), ("enc_time_frac", "CPU time")]
y = 0
ticks, labels = [], []
for n in names:
    for key, lab in measures:
        e = 100 * P[n][key]
        ax.barh(y, e, color="#5a5a5a", height=0.75, edgecolor="white", linewidth=1)
        ax.barh(y, 100 - e, left=e, color="#c8c8c8", height=0.75, edgecolor="white", linewidth=1)
        if 100 - e >= 8:
            ax.text(e + (100 - e) / 2, y, f"{100 - e:.0f} %", va="center", ha="center", fontsize=7, color=INK)
        ticks.append(y); labels.append(f"{n}: {lab}" if key == "enc_param_frac" else lab)
        y += 1
    y += 0.6
ax.set_yticks(ticks, labels, fontsize=7)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Share [%]")
style(ax, grid=None)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color="#5a5a5a", label="Encoder"), Patch(color="#c8c8c8", label="Decoder and head")], loc="lower right",
          bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False)
tag(ax, "b", "Shares of encoder and decoder")
save(fig, "fig_cost_model")

# ------------------------------------------------------------------ Fig. learning curves
txt = open(f"{REPO}/results/phase5_summary.md", encoding="utf-8").read()
def table(title):
    block = txt.split(title)[1].split("\n\n")[1]
    out = []
    for l in block.splitlines()[2:]:
        c = [x.strip() for x in l.strip("|").split("|")]
        n = 76 if c[0].startswith("all") else int(c[0])
        num = lambda s: [float(v) for v in re.findall(r"[-+]?\d+\.\d+", s)]
        out.append((n, *num(c[3]), *num(c[6])))
    return np.array(out)
curves = {"TinyNetD-FPN": (table("**Tiny, labels only**"), BLUE, "o"), "FPN-R50": (table("**FPN-R50, labels only**"), ORANGE, "s")}
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.4), layout="constrained")
for k, (ax, col, ylabel) in enumerate(zip(axes, (1, 4), ("Test Dice [%]", "Test pore F1 [%]"))):
    for name, (t, color, marker) in curves.items():
        ax.fill_between(t[:, 0], t[:, col + 1], t[:, col + 2], color=color, alpha=0.14, linewidth=0)
        ax.plot(t[:, 0], t[:, col], marker=marker, color=color, markersize=4, markeredgecolor="white", markeredgewidth=0.6,
                linewidth=1.3, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xticks([5, 10, 20, 40, 76], ["5\n(4 h)", "10\n(8 h)", "20\n(15 h)", "40\n(30 h)", "76\n(57 h)"])
    ax.set_xlabel("Training images (annotator hours)")
    ax.set_ylabel(ylabel)
    style(ax)
    tag(ax, "ab"[k], ("Test Dice", "Test pore F1")[k])
axes[0].legend(frameon=False, loc="lower right")
save(fig, "fig_learning_curves")

# ------------------------------------------------------------------ Fig. porosity agreement and size distributions
mag = {r["name"]: float(r["magnification"]) for r in csv.DictReader(open(f"{REPO}/data/metadata.csv"))}
fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.45), gridspec_kw={"width_ratios": [1, 1, 1.25]}, layout="constrained")
for k, (ax, m, color) in enumerate(zip(axes[:2], ("TinyNetD-FPN", "FPN-R50"), (BLUE, ORANGE))):
    r = list(MET["models"][m]["test"].values())
    p = 100 * np.array([x["porosity_pred"] for x in r]); g = 100 * np.array([x["porosity_gt"] for x in r])
    d = p - g
    ba = json.load(open(f"{REPO}/results/measurement_analysis.json"))["bland_altman"][m]   # clustered limits
    bias, (lo, hi) = ba["bias"], ba["loa"]
    ax.scatter((p + g) / 2, d, s=8, color=color, alpha=0.75, linewidth=0)
    for yv, ls in ((bias, "-"), (lo, "--"), (hi, "--")):
        ax.axhline(yv, color=MUTED, linewidth=0.7, linestyle=ls)
    ax.text(0.98, hi, neg(f"Upper limit {hi:+.1f}"), transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7, bbox=BOX)
    ax.text(0.98, lo, neg(f"Lower limit {lo:+.1f}"), transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=7, bbox=BOX)
    ax.text(0.98, bias, neg(f"Bias {bias:+.2f}"), transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7, bbox=BOX)
    ax.set_xlabel("Mean areal pore fraction [%]")
    ax.set_ylim(-35, 35)
    style(ax)
    tag(ax, "ab"[k], f"Pore-fraction agreement, {m}")
axes[0].set_ylabel("Predicted − labelled pore fraction [pp]")
ax = axes[2]
edges = np.array(MET["psd_edges"]); merge = 2
nb = (len(edges) - 1) // merge * merge
e2 = edges[:nb + 1:merge]; centres = 10 ** ((e2[:-1] + e2[1:]) / 2)
rebin = lambda h: np.asarray(h[:nb], float).reshape(-1, merge).sum(axis=1)
for label, model, color, lw in (("Label masks", None, INK, 1.5), ("TinyNetD-FPN", "TinyNetD-FPN", BLUE, 1.2), ("FPN-R50", "FPN-R50", ORANGE, 1.2)):
    rows_ = list(MET["models"][model or "TinyNetD-FPN"]["test"].values())
    h = rebin(np.sum([r["psd_gt" if model is None else "psd_pred"] for r in rows_], axis=0))
    ax.plot(centres, 100 * h / h.sum(), color=color, linewidth=lw, label=label)
ax.axvspan(2, 50, color=GRID, alpha=0.8, linewidth=0)
ax.text(10, 8, "meso-\npores", ha="center", va="center", fontsize=7, color=MUTED)
ax.set_xscale("log"); ax.set_xlim(1, 3e4)
ax.xaxis.set_major_formatter(PLAIN)
ax.yaxis.set_major_locator(MultipleLocator(5))
ax.set_xlabel("Local pore diameter [nm]")
ax.set_ylabel("Pore area fraction per 0.2 decade [%]")
ax.legend(frameon=False, loc="upper left")
style(ax)
tag(ax, "c", "Pooled pore-size distributions")
save(fig, "fig_porosity_psd")
print("ok")

# ------------------------------------------------------------------ Workflow panel (d): pore-size histogram of image 515
# 14 separated pores of the label mask of image 515 (x70,000, 1.42 nm/px), bins of 0.2 decade.
edges = 10 ** np.arange(1.6, 2.61, 0.2)
counts = [3, 2, 4, 3, 2]
fig, ax = plt.subplots(figsize=(34 * MM, 27 * MM), layout="constrained")
ax.axvspan(8, 50, color=GRID, linewidth=0)
ax.text(20, 3.7, "Meso", ha="center", fontsize=6.5, color=MUTED)
ax.text(300, 3.7, "Macro", ha="center", fontsize=6.5, color=MUTED)
ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=TINY, edgecolor="white", linewidth=0.6)
ax.set_xscale("log"); ax.set_xlim(8, 1200); ax.set_ylim(0, 4.3)
ax.xaxis.set_major_formatter(PLAIN)
ax.set_xlabel("$d_\\mathrm{eq}$ [nm]", fontsize=7, labelpad=1)
ax.set_ylabel("Pores", fontsize=7, labelpad=1)
ax.tick_params(labelsize=6.5)
style(ax, grid=None)
fig.savefig(f"{OUT}/wf_psd.pdf"); plt.close(fig)
