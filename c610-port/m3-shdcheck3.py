import json
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open

D = "/models/minicpm5.16a3.v0314-st"
idx = json.load(open(D + "/model.safetensors.index.json"))["weight_map"]


def get(name):
    with safe_open(os.path.join(D, idx[name]), framework="pt") as sf:
        return sf.get_tensor(name).float()


r0 = torch.load("/tmp/m3shd_r0.pt", map_location="cpu")
r1 = torch.load("/tmp/m3shd_r1.pt", map_location="cpu")
x = r0["x"]
ti = r0["topk_i"]
tw = r0["topk_w"]

sel = (ti == 3).nonzero(as_tuple=False)
toks = sel[:, 0]
wts = tw[toks, sel[:, 1]]
xs = x[toks]
print(f"e3 tokens={toks.tolist()[:6]} (n={len(toks)}) weights={[round(v, 4) for v in wts.tolist()[:6]]}")

E = 3
g0 = get(f"model.layers.1.mlp.experts.{E}.gate_proj.weight")
u0 = get(f"model.layers.1.mlp.experts.{E}.up_proj.weight")
d0 = get(f"model.layers.1.mlp.experts.{E}.down_proj.weight")
xv = xs.bfloat16().float()
partials = []
for rk, rows, cols in ((0, slice(0, 256), slice(0, 256)),
                       (1, slice(256, 512), slice(256, 512))):
    g = xv @ g0[rows].bfloat16().float().T
    u = xv @ u0[rows].bfloat16().float().T
    h = F.silu(g) * u
    y = h @ d0[:, cols].bfloat16().float().T
    partials.append(y)
    print(f"cpu e3 r{rk}: g absmax={g.abs().max():.4g} g0={[round(v, 4) for v in g[0, :4].tolist()]} "
          f"u absmax={u.abs().max():.4g} h absmax={h.abs().max():.4g} "
          f"h0={[round(v, 4) for v in h[0, :4].tolist()]} "
          f"ypart absmax={y.abs().max():.4g} y0={[round(v, 4) for v in y[0, :4].tolist()]}")
y_full = partials[0] + partials[1]
print(f"cpu e3 y_full (post-AR): absmax={y_full.abs().max():.4g} "
      f"y0={[round(v, 4) for v in y_full[0, :4].tolist()]}")
ey = r0.get("e3_y")
if ey is not None:
    d = (ey - y_full).abs().max()
    print(f"shim e3_y rows={tuple(ey.shape)} absmax={ey.abs().max():.4g} "
          f"y0={[round(v, 4) for v in ey[0, :4].tolist()]}  |maxdiff| vs cpu = {d:.4g}")
else:
    print("shim e3_y: MISSING from payload")

# full routed reconstruction with shim set + weights
routed = torch.zeros(2048)
for e, w in zip(ti[0].tolist(), tw[0].tolist()):
    gi = get(f"model.layers.1.mlp.experts.{e}.gate_proj.weight")
    ui = get(f"model.layers.1.mlp.experts.{e}.up_proj.weight")
    di = get(f"model.layers.1.mlp.experts.{e}.down_proj.weight")
    routed += w * expert_out_full(x[0], gi, ui, di) if False else w * (
        (F.silu(x[0].bfloat16().float() @ gi.bfloat16().float().T)
         * (x[0].bfloat16().float() @ ui.bfloat16().float().T))
        @ di.bfloat16().float().T)
print(f"cpu routed row0 (shim set): absmax={routed.abs().max():.4g} "
      f"x0={[round(v, 4) for v in routed[:4].tolist()]}")
print(f"shim routed row0         : absmax={r0['routed_out'][0].abs().max():.4g} "
      f"x0={[round(v, 4) for v in r0['routed_out'][0, :4].tolist()]}")
print("SHD3-CHECK-DONE")
