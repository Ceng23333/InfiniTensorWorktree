#!/usr/bin/env python
"""ah_iter4b_gemm_probe: is torch.matmul on the (in,out) wT copies ==
C.matmul_ (pre-edit ic path) on the SAME operands? And what shape/orientation
do the model Linear weights actually have?"""
import os, sys
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
import torch as _torch
import torch.nn.functional as _F

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
from m9_captured_paged import CapturedPagedDecoder
from infinicore import context as _ictx, from_torch

MODEL = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-8B")

mp, ms, svc, tok, cfg, engine = m8.build_all(MODEL, pool_source=m8.POOL_SRC)
dec = CapturedPagedDecoder(mp, svc)   # NOT captured — eager fallbacks? state != READY
# eager closures: _run falls back only when state != READY; we never capture.
layer = dec.layers[0]
w = layer.self_attn.q_proj.weight
print("q_proj weight shape", tuple(w.shape), "is_leaf of", type(layer.self_attn.q_proj).__name__,
      "_w_is_wT:", getattr(layer.self_attn.q_proj, "_w_is_wT", None))
for nm, mod in (("k_proj", layer.self_attn.k_proj), ("o_proj", layer.self_attn.o_proj),
                ("gate", layer.mlp.gate_proj), ("down", layer.mlp.down_proj)):
    print(nm, tuple(mod.weight.shape), getattr(mod, "_w_is_wT", None))

ln1 = dec.ln1_t[0]
ln1.fill_(0.0); ln1 += 0.01
wq_t = dec._wqkv[0][0]
print("wq_t shape", tuple(wq_t.shape))
# torch matmul (iter-4b path)
q_torch = ln1 @ wq_t
# ic matmul (pre-edit path) on the SAME (in,out) tensor
h_ic = dec.q2_t[0].clone()
from infinitorch import from_torch as _ft
wh = _ft(wq_t.contiguous())
_ictx.retain_external(wh._prov.data, wh._prov.nbytes)
C = dec._C
C.matmul_(dec.q2[0]._u, dec.ln1[0]._u, wh._u, 1.0)
_torch.cuda.synchronize()
q_ic = dec.q2_t[0].clone()
print("torch-vs-ic q diff:", float((q_torch - q_ic).abs().max()))
print("q_torch[:6]", q_torch[0, :6].tolist())
print("q_ic[:6]   ", q_ic[0, :6].tolist())
# module forward reference (the model's own GEMM, HF-native)
with _torch.no_grad():
    q_mod = layer.self_attn.q_proj(ln1)
print("module fwd shape", tuple(q_mod.shape), "torch-vs-module diff:",
      float((q_torch - q_mod).abs().max()))
