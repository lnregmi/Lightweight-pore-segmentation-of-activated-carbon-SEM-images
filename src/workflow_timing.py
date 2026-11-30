"""CPU time and peak memory of the complete workflow per SEM image, on one thread.

Stages: (a) reading the image and its pixel size, (b) TinyNetD-FPN (PyTorch FP32, or the INT8 ONNX
Runtime model with --int8), (c) the filter of the fold, (d) watershed separation into pore instances,
(e) local thickness and pore-size distribution. Every image of cv5 fold 0 test set, 3 passes, median.
Peak memory: the largest resident set size of the process (ru_maxrss) after the run.

Usage:  python -m src.workflow_timing [--int8]
Writes results/workflow_timing.json.
"""

import argparse
import json
import resource
import time

import numpy as np
import torch

from src.data import PROJECT_ROOT, FullImageDataset, pixel_sizes, samples_by_name
from src.models import build_model
from src.phase4_filter import OUT_JSON as FILTER_JSON
from src.phase4_filter import apply_filter
from src.pores import NECK, local_thickness, split_pores
from src.splits import load_fold
from src.train import CHECKPOINT_DIR

MODEL, FOLD, PASSES = "TinyNetD-FPN", 0, 3


@torch.inference_mode()
def network(int8: bool):
    """prob(image tensor 1x1xHxW, scale tensor) -> HxW probabilities, as in src/predict_probs.py."""
    torch.set_num_threads(1)
    if int8:
        from src.deploy_int8 import ONNX_DIR, Core, load, ort_runner, pipeline, policy, session
        model = load(MODEL, FOLD, 0)
        core, decide = Core(model).eval(), policy(model)
        run = ort_runner(session(ONNX_DIR / f"{MODEL}_cv5-f{FOLD}_seed0.int8.onnx", 1))

        def prob(image, scale):
            nm = float(scale[0, 0])
            return pipeline(run, image, nm, *decide(nm), core.uses_scale).float().sigmoid()[0, 0].numpy()
        return prob
    model = build_model(MODEL, pretrained=False).eval()
    model.load_state_dict(torch.load(CHECKPOINT_DIR / MODEL / f"cv5-f{FOLD}_seed0.pt", map_location="cpu", weights_only=True))
    return lambda image, scale: model(image, scale).sigmoid()[0, 0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--int8", action="store_true")
    args = ap.parse_args()
    net = network(args.int8)
    choice = json.load(open(FILTER_JSON))["models"][MODEL]["choices"][FOLD]["any"]
    nm_of = pixel_sizes()
    stages = {k: [] for k in ("read", "network", "filter", "watershed", "thickness", "total")}
    data = FullImageDataset(samples_by_name(load_fold("cv5", FOLD)["test"]))
    for i in range(len(data)):
        best = {}
        for _ in range(PASSES):
            t = [time.perf_counter()]
            image, _, name, scale = data[i]
            image, scale = image[None], torch.as_tensor(scale)[None]
            nm = nm_of[name]
            t.append(time.perf_counter())
            with torch.inference_mode():
                prob = net(image, scale)
            t.append(time.perf_counter())
            kept = apply_filter(prob > 0.5, prob, nm, *choice)
            t.append(time.perf_counter())
            split_pores(kept, NECK)
            t.append(time.perf_counter())
            th = local_thickness(kept)
            np.histogram(np.log10(th[kept] * nm), bins=np.round(np.arange(-0.5, 4.81, 0.1), 2))
            t.append(time.perf_counter())
            dt = np.diff(t) * 1000
            for k, v in zip(("read", "network", "filter", "watershed", "thickness"), dt):
                best.setdefault(k, []).append(v)
            best.setdefault("total", []).append(dt.sum())
        for k in stages:
            stages[k].append(float(np.median(best[k])))
    out = {k: {"median_ms": float(np.median(v)), "p90_ms": float(np.percentile(v, 90))} for k, v in stages.items()}
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out["images"] = len(stages["total"])
    import platform
    cpu = platform.processor()
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    out["cpu"] = cpu
    p = PROJECT_ROOT / "results" / f"workflow_timing{'_int8' if args.int8 else ''}.json"
    json.dump(out, open(p, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
