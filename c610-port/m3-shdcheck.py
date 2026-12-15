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
cfg = json.load(open(D + "/config.json"))
SCALE = cfg["routed_scaling_factor"]
TOPK = cfg["num_experts_per_tok"]

print("== routed row-0 faithful check ==")
ti = r0["topk_i"][0]
tw = r0["topk_w"][0]
print("shim route row0 ids:", ti.tolist())
print("shim route row0 w  :", [round(v, 4) for v in tw.tolist()])


def expert_out(xv, gi, ui, di):
    xv = xv.bfloat16().float()
    return (F.silu(xv @ gi.bfloat16().float().T)
            * (xv @ ui.bfloat16().float().T)) @ di.bfloat16().float().T


routed_ckpt = torch.zeros(2048)
for e, w in zip(ti.tolist(), tw.tolist()):
    gi = get(f"model.layers.1.mlp.experts.{e}.gate_proj.weight")
    ui = get(f"model.layers.1.mlp.experts.{e}.up_proj.weight")
    di = get(f"model.layers.1.mlp.experts.{e}.down_proj.weight")
    routed_ckpt += w * expert_out(x[0], gi, ui, di)
print(f"ckpt-faithful routed (shim set): absmax={routed_ckpt.abs().max():.4g} "
      f"x0={[round(v, 4) for v in routed_ckpt[:4].tolist()]}")
print(f"shim routed_out row0           : absmax={r0['routed_out'][0].abs().max():.4g} "
      f"x0={[round(v, 4) for v in r0['routed_out'][0, :4].tolist()]}")
print("HF truth routed row0 (139-set) : absmax=0.208 x0=[-0.033, -0.0178, -0.0124, -0.0106]")

print("== shared rank partials (compare vs [M3SHD] shared r0/r1 log prints) ==")
for rk, rows in ((0, slice(0, 256)), (1, slice(256, 512))):
    sg = get("model.layers.1.mlp.shared_experts.gate_proj.weight")[rows]
    su = get("model.layers.1.mlp.shared_experts.up_proj.weight")[rows]
    xv = x.bfloat16().float()
    g = xv @ sg.bfloat16().float().T
    u = xv @ su.bfloat16().float().T
    h = F.silu(g) * u
    print(f"cpu r{rk}: g absmax={g.abs().max():.4g} g0={[round(v, 4) for v in g[0, :4].tolist()]} "
          f"u absmax={u.abs().max():.4g} h absmax={h.abs().max():.4g} "
          f"h0={[round(v, 4) for v in h[0, :4].tolist()]}")

print("SHD2-CHECK-DONE")
