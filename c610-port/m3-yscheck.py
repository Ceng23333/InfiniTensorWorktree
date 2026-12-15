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
x = r0["x"]
ti = r0["topk_i"]
tw = r0["topk_w"]
ys = r0.get("ys") or {}
print("experts in payload ys:", len(ys))


def cpu_y(e, toks):
    gi = get(f"model.layers.1.mlp.experts.{e}.gate_proj.weight")
    ui = get(f"model.layers.1.mlp.experts.{e}.up_proj.weight")
    di = get(f"model.layers.1.mlp.experts.{e}.down_proj.weight")
    xv = x[toks].bfloat16().float()
    g = xv @ gi[:256].bfloat16().float().T
    u = xv @ ui[:256].bfloat16().float().T
    h = F.silu(g) * u
    p0 = h @ di[:, :256].bfloat16().float().T
    g1 = xv @ gi[256:].bfloat16().float().T
    u1 = xv @ ui[256:].bfloat16().float().T
    h1 = F.silu(g1) * u1
    p1 = h1 @ di[:, 256:].bfloat16().float().T
    return p0 + p1


bad = []
for e, y_shim in sorted(ys.items()):
    sel = (ti == e).nonzero(as_tuple=False)
    toks = sel[:, 0]
    w = tw[toks, sel[:, 1]]
    yc = cpu_y(e, toks)
    d = float((y_shim - yc).abs().max())
    if d > 5e-3:
        bad.append((e, d, tuple(y_shim.shape)))
print(f"vector-mismatched experts: {len(bad)}/{len(ys)}")
for e, d, shp in bad[:20]:
    print(f"  e={e} maxdiff={d:.4g} shape={shp}")

# shared output vector check
sg = get("model.layers.1.mlp.shared_experts.gate_proj.weight")
su = get("model.layers.1.mlp.shared_experts.up_proj.weight")
sd = get("model.layers.1.mlp.shared_experts.down_proj.weight")
xv = x.bfloat16().float()
sh = (F.silu(xv @ sg.bfloat16().float().T) * (xv @ su.bfloat16().float().T)) \
    @ sd.bfloat16().float().T
so = r0.get("shared_out")
if so is not None:
    d = float((so - sh).abs().max())
    print(f"shared_out vector check: |shim - cpu_ckpt| max = {d:.4g} "
          f"(shim absmax {so.abs().max():.4g}, cpu {sh.abs().max():.4g})")

# manual accumulate per token vs shim routed_out
manual = torch.zeros_like(r0["routed_out"])
for e, y_shim in ys.items():
    sel = (ti == e).nonzero(as_tuple=False)
    toks = sel[:, 0]
    w = tw[toks, sel[:, 1]].unsqueeze(-1)
    manual.index_add_(0, toks, y_shim * w.to(manual.dtype))
print(f"manual sum(shim ys * w): absmax={manual.abs().max():.4g} "
      f"row0={[round(v, 4) for v in manual[0, :4].tolist()]}")
print(f"shim routed_out        : absmax={r0['routed_out'].abs().max():.4g} "
      f"row0={[round(v, 4) for v in r0['routed_out'][0, :4].tolist()]}")
d = float((manual - r0["routed_out"]).abs().max())
print(f"|manual - shim routed_out| max = {d:.4g}")
print("YS-CHECK-DONE")
