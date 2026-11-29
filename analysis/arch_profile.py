"""Encoder/decoder split of parameters, FLOPs and one-thread CPU time (fractions; Xeon cloud CPU)."""
import json, sys, statistics, time
sys.path.insert(0, sys.argv[1])
import torch
from src.models import build_model
from src.resources import count_flops
torch.set_num_threads(1)

def ms(fn, x, repeats=5):
    with torch.inference_mode():
        fn(x); t = []
        for _ in range(repeats):
            s = time.perf_counter(); fn(x); t.append(1000 * (time.perf_counter() - s))
    return statistics.median(t)

class Enc(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m.net.encoder((x - self.m.mean) / self.m.std)

out = {}
x = torch.zeros(1, 1, 896, 1280)
for name in ["TinyNetD-FPN", "MobileNetV3L-FPN256", "FPN-R50"]:
    m = build_model(name, pretrained=False).eval()
    enc = Enc(m).eval()
    p_all = sum(p.numel() for p in m.parameters()); p_enc = sum(p.numel() for p in m.net.encoder.parameters())
    f_all, f_enc = count_flops(m), count_flops(enc)
    t_all, t_enc = ms(m, x), ms(enc, x)
    out[name] = {"params_m": p_all / 1e6, "enc_param_frac": p_enc / p_all, "gflops": f_all / 1e9,
                 "enc_flop_frac": f_enc / f_all, "enc_time_frac": t_enc / t_all,
                 "channels": list(m.net.encoder.out_channels)}
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[name].items()}, flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
