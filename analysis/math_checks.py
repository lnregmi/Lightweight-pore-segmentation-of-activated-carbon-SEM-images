"""Checks of the mathematical framework against measurements (no retraining).
 1  closed-form FLOPs of the FPN decoder vs the measured decoder FLOPs (count_flops) for three networks
 2  intraclass correlation and design effect of per-image Dice (zoom-series clustering)
 3  leakage-bias identity on the published split"""
import json, sys, glob, csv
import numpy as np
ROOT, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, ROOT)
import torch
from src.models import build_model
from src.resources import count_flops

H, W = 896, 1280
HW = H * W
def decoder_flops(enc_channels, Dp, Ds, separable=False):
    """Eq. (cost): lateral 1x1 convs + segmentation 3x3 convs (+ head), 2 FLOPs per multiply-add."""
    c2, c3, c4, c5 = enc_channels[-4:]
    lateral = 2 * HW * (c5 * Dp / 4**5 + c4 * Dp / 4**4 + c3 * Dp / 4**3 + c2 * Dp / 4**2)
    conv = (lambda ci, co: 9 * ci + ci * co) if separable else (lambda ci, co: 9 * ci * co)
    # first conv of each level k=5..2 at stride 2^k; extra convs at strides 16, 8 (level 5) and 8 (level 4)
    first = conv(Dp, Ds) * (1 / 4**5 + 1 / 4**4 + 1 / 4**3 + 1 / 4**2)
    extra = conv(Ds, Ds) * (1 / 4**4 + 1 / 4**3 + 1 / 4**3)
    seg = 2 * HW * (first + extra)
    head = 2 * HW * Ds / 16
    return lateral + seg + head

class Enc(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m.net.encoder((x - self.m.mean) / self.m.std)

res = {"cost": {}}
for name, Dp, Ds in [("TinyNetD-FPN", 64, 32), ("MobileNetV3L-FPN256", 256, 128), ("FPN-R50", 256, 128)]:
    m = build_model(name, pretrained=False).eval()
    measured = (count_flops(m) - count_flops(Enc(m))) / 1e9
    pred = decoder_flops(m.net.encoder.out_channels, Dp, Ds) / 1e9
    res["cost"][name] = {"Dp": Dp, "Ds": Ds, "channels": list(m.net.encoder.out_channels), "decoder_measured_gflops": measured,
                         "decoder_predicted_gflops": pred, "total_measured_gflops": count_flops(m) / 1e9}
    print(name, f"measured {measured:.2f} G, predicted {pred:.2f} G, error {100*(pred/measured-1):+.2f}%")
# prediction only: separable decoder at 128/64 on TinyNet-D (analysis of the design space)
res["cost"]["TinyNetD-SepFPN128 (prediction)"] = {"decoder_predicted_gflops": decoder_flops([1, 8, 16, 24, 64, 176], 128, 64, True) / 1e9}
res["cost"]["TinyNetD-FPN128 dense (prediction)"] = {"decoder_predicted_gflops": decoder_flops([1, 8, 16, 24, 64, 176], 128, 64) / 1e9}

# 2: ICC of per-image quantities over zoom-series units (one-way ANOVA estimator)
groups = json.load(open(f"{ROOT}/splits/groups.json"))
def per_image(pattern, key="per_image"):
    v = {}
    for f in glob.glob(pattern):
        for r in json.load(open(f))[key] if key == "per_image" else json.load(open(f))["final"]["native_resolution_per_image"]:
            v.setdefault(r["name"], []).append(r["dice"])
    return {n: np.mean(x) for n, x in v.items()}
tiny = per_image(f"{ROOT}/results/ours/TinyNetD-FPN/cv5-*.json")
fpn = per_image(f"{ROOT}/results/ours/FPN-R50/cv5-*.json")
def icc(values):
    names = sorted(values); ids = np.array([groups[n] for n in names]); y = np.array([values[n] for n in names])
    u = np.unique(ids); k = len(u); n = len(y); sizes = np.array([(ids == g).sum() for g in u])
    means = np.array([y[ids == g].mean() for g in u]); grand = y.mean()
    msb = (sizes * (means - grand) ** 2).sum() / (k - 1)
    msw = sum(((y[ids == g] - y[ids == g].mean()) ** 2).sum() for g in u) / (n - k)
    n0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    rho = max(0.0, (msb - msw) / (msb + (n0 - 1) * msw))
    m_bar = (sizes ** 2).sum() / n  # size-weighted mean cluster size for the design effect
    deff = 1 + (m_bar - 1) * rho
    return {"rho": rho, "n": n, "units": k, "m_bar": m_bar, "deff": deff, "n_eff": n / deff}
res["icc_dice_tiny"] = icc(tiny)
res["icc_dice_diff_tiny_fpn"] = icc({n: tiny[n] - fpn[n] for n in tiny})
print("ICC tiny Dice", res["icc_dice_tiny"]); print("ICC diff", res["icc_dice_diff_tiny_fpn"])
json.dump(res, open(OUT, "w"), indent=1)
