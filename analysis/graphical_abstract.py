"""Graphical abstract (Elsevier: at least 1328 x 531 px, read from left to right).
Usage: python graphical_abstract.py <repo> <paper figures dir>"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO, FIG = sys.argv[1:3]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9, "pdf.fonttype": 42})
BLUE, ORANGE, GREEN, INK, MUTED = "#0072B2", "#D55E00", "#009E73", "#222222", "#777777"

fig = plt.figure(figsize=(13.28 / 2.0, 5.31 / 2.0), dpi=300)
W = [0.02, 0.27, 0.52, 0.765]
titles = ("SEM zoom series", "TinyNetD-FPN", "Multiscale pore sizes", "Calibrated uncertainty")
subs = ("grouped by keypoint matching\n(no leakage between folds)", "0.95 M parameters\n0.25 s per image, 1 CPU thread",
        "bin-wise estimator, validated\non synthetic microstructures", "group-aware conformal\n90 % intervals")
colors = (MUTED, BLUE, GREEN, ORANGE)
for x, t, s, c in zip(W, titles, subs, colors):
    fig.patches.append(FancyBboxPatch((x, 0.05), 0.215, 0.9, boxstyle="round,pad=0.004,rounding_size=0.02",
                                      transform=fig.transFigure, facecolor="none", edgecolor=c, linewidth=1.4, zorder=-1))
    fig.text(x + 0.1075, 0.88, t, ha="center", va="center", fontsize=9, fontweight="bold", color=c)
    fig.text(x + 0.1075, 0.13, s, ha="center", va="center", fontsize=6.6, color=INK, linespacing=1.15)
for x in W[:-1]:
    fig.patches.append(FancyArrowPatch((x + 0.218, 0.5), (x + 0.247, 0.5), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=10, color=INK, linewidth=1.0))
# 1: zoom series as stacked frames
ax = fig.add_axes([W[0] + 0.02, 0.27, 0.175, 0.52]); ax.axis("off")
img = plt.imread(f"{FIG}/arch_sem_input.png")
for k, off in enumerate((0.0, 0.12, 0.24)):
    ax.imshow(img, extent=(off, off + 1, -off, 1 - off), zorder=k)
    ax.plot([off, off + 1, off + 1, off, off], [-off, -off, 1 - off, 1 - off, -off], color="white", linewidth=0.8, zorder=k)
ax.set_xlim(0, 1.26); ax.set_ylim(-0.26, 1.02)
# 2: SEM -> mask
ax = fig.add_axes([W[1] + 0.012, 0.3, 0.19, 0.48]); ax.axis("off")
ax.imshow(np.hstack([plt.imread(f"{FIG}/arch_sem_input.png")[:, :, :3], np.ones((251, 12, 3)),
                     plt.imread(f"{FIG}/arch_mask_output.png")[:, :, :3]]))
# 3: merged PSD of the widest zoom series
P = json.load(open(f"{REPO}/results/multiscale_validation.json"))
raw = P["raw"]; edges = np.asarray(raw["edges"]); c = 10 ** ((edges[:-1] + edges[1:]) / 2)
r0 = raw["reps"][0]; truth = np.asarray(r0["truth"]); est = r0["cases"]["nested|4.0"]
phi, n = np.asarray(est["phi"]), np.asarray(est["n"])
ax = fig.add_axes([W[2] + 0.035, 0.32, 0.165, 0.46])
ok = truth > 0
ax.fill_between(c[ok], 100 * truth[ok], step="mid", color="#cfcfcf", label="truth")
m = n > 0
ax.step(c[m], 100 * phi[m], where="mid", color=GREEN, linewidth=1.2, label="merged")
ax.set_xscale("log"); ax.set_yticks([]); ax.tick_params(labelsize=6, length=2)
ax.set_xticks([10, 1000]); ax.set_xticklabels(["10 nm", "1 µm"])
for s_ in ("top", "right", "left"):
    ax.spines[s_].set_visible(False)
ax.legend(frameon=False, fontsize=6, loc="upper left", handlelength=1)
# 4: intervals
ax = fig.add_axes([W[3] + 0.03, 0.32, 0.17, 0.46])
sys.path.insert(0, REPO)
from src.measurement_analysis import group_conformal   # real group-aware intervals of 18 test images
from src.phase10 import load_results
iv = group_conformal(load_results()[1]["TinyNetD-FPN"]["test"])
rows = sorted(iv.values(), key=lambda r: r["p_hat"])[::7][:18]
x = np.arange(len(rows))
ax.vlines(x, [100 * r["lo"] for r in rows], [100 * r["hi"] for r in rows], color=ORANGE, alpha=0.5, linewidth=2)
ax.scatter(x, [100 * r["p_hat"] for r in rows], s=6, color=ORANGE)
ax.scatter(x, [100 * r["p"] for r in rows], s=6, marker="x", color=INK, linewidth=0.6)
ax.set_xticks([]); ax.set_yticks([]); ax.set_ylabel("pore fraction", fontsize=6)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
fig.savefig(f"{FIG}/../graphical_abstract.pdf")
fig.savefig(f"{FIG}/../graphical_abstract.png", dpi=300)
print("ok")
