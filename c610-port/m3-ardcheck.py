import json
import os
import re

import torch
import torch.nn.functional as F
from safetensors import safe_open

D = "/models/minicpm5.16a3.v0314-st"
idx = json.load(open(D + "/model.safetensors.index.json"))["weight_map"]


def get(name):
    with safe_open(os.path.join(D, idx[name]), framework="pt") as sf:
        return sf.get_tensor(name).float()


r0 = torch.load("/tmp/m3shd_r0.pt", map_location="cpu")
x = r0["x"]
ti = r0["topk_i"]      # [T, top_k] full routing
tw = r0["topk_w"]
order = sorted(set(ti.reshape(-1).tolist()))
print("visit order:", order)

# CPU per-expert partial absmax (per rank) and sum absmax, in visit order
cpu_pre0, cpu_pre1, cpu_sum = [], [], []
for e in order:
    sel = (ti == e).nonzero(as_tuple=False)
    toks = sel[:, 0]
    xs = x[toks]
    gi = get(f"model.layers.1.mlp.experts.{e}.gate_proj.weight")
    ui = get(f"model.layers.1.mlp.experts.{e}.up_proj.weight")
    di = get(f"model.layers.1.mlp.experts.{e}.down_proj.weight")
    xv = xs.bfloat16().float()
    parts = []
    for rows, cols in ((slice(0, 256), slice(0, 256)),
                       (slice(256, 512), slice(256, 512))):
        g = xv @ gi[rows].bfloat16().float().T
        u = xv @ ui[rows].bfloat16().float().T
        h = F.silu(g) * u
        parts.append(h @ di[:, cols].bfloat16().float().T)
    cpu_pre0.append(parts[0].abs().max().item())
    cpu_pre1.append(parts[1].abs().max().item())
    cpu_sum.append((parts[0] + parts[1]).abs().max().item())

# parse the ARDBG lines (rank0 interleaved) between the e3 marker and split
lines = []
with open("/tmp/m3ardbg.txt", errors="replace") as f:
    for ln in f:
        m = re.search(r"\[ARDBG\] r(\d) c\d+ (PRE|POST) std=\S+ absmax=(\S+)", ln)
        if m:
            try:
                lines.append((int(m.group(1)), m.group(2), float(m.group(3))))
            except ValueError:
                pass  # interleaved-corrupted line, skip

# rank0 stream: PRE,POST pairs in call order
r0seq = [(v, k) for (r, k, v) in lines if r == 0]
pres0 = [v for (v, k) in r0seq if k == "PRE"]
posts0 = [v for (v, k) in r0seq if k == "POST"]
r1seq = [(v, k) for (r, k, v) in lines if r == 1]
pres1 = [v for (v, k) in r1seq if k == "PRE"]
posts1 = [v for (v, k) in r1seq if k == "POST"]
# the slice starts AFTER expert order[2] (=3, the dump trigger) has AR'd,
# so slice call i pairs with expert order[i+3]
OFF = 3
n = min(len(pres0), len(cpu_pre0) - OFF)
print(f"parsed r0: {len(pres0)} PRE, {len(posts0)} POST; experts={len(cpu_pre0)}; using {n}")
bad = 0
for i in range(n):
    e = order[i + OFF]
    dp0 = abs(pres0[i] - cpu_pre0[i + OFF])
    dp1 = abs(pres1[i] - cpu_pre1[i + OFF]) if i < len(pres1) else -1
    ds0 = abs(posts0[i] - cpu_sum[i + OFF]) if i < len(posts0) else -1
    ok = dp0 < 5e-3 and (dp1 < 5e-3) and (ds0 < 5e-3)
    if not ok:
        bad += 1
        if bad <= 15:
            print(f"MISMATCH e={e}: PRE0 {pres0[i]:.4g} vs {cpu_pre0[i + OFF]:.4g} | "
                  f"PRE1 {pres1[i] if i < len(pres1) else -1:.4g} vs {cpu_pre1[i + OFF]:.4g} | "
                  f"POST0 {posts0[i] if i < len(posts0) else -1:.4g} vs {cpu_sum[i + OFF]:.4g}")
print(f"TOTAL mismatched experts: {bad}/{n}")
print("ARD-CHECK-DONE")
