#!/usr/bin/env python
"""M9cap probe2: per-segment intermediate compare, decoder vs eager hooks."""
import os
import sys

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
os.environ["M9CAP_EAGER"] = "ln1,proj,pre_attn,o,ln2,mlpa,act,mlpb,lnf,lmh"
os.environ["M8_CAPTURE"] = "1"

import torch as _torch

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))

import m8_vllm_paged as m8
from m9_captured_paged import CapturedPagedDecoder
from infinicore import context as _ictx

MODEL = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-0.6B")
mp, ms, svc, tok, cfg, engine = m8.build_all(MODEL, pool_source=m8.POOL_SRC)
ids = tok("The capital of France is")["input_ids"]
ids_t = _torch.tensor(ids, dtype=_torch.int64)
nl = cfg.num_hidden_layers

dec = CapturedPagedDecoder(mp, svc, partial=True)  # all eager

tt = lambda t: t if isinstance(t, _torch.Tensor) else t.to_torch()

refs = {}
ENABLE = [False]
import vllm_compat_v3 as _vc
_name_by_id = {}
def hook(mod, name):
    _name_by_id[id(mod)] = name

def _wrap(cls):
    orig = cls.forward
    def f(self, *a, **k):
        out = orig(self, *a, **k)
        if ENABLE[0]:
            name = _name_by_id.get(id(self))
            if name:
                if name.startswith("ln2_"):
                    refs[name] = tt(out[0]).detach().clone()
                    refs["res_" + name] = tt(out[1]).detach().clone()
                else:
                    t = out[0] if isinstance(out, tuple) else out
                    refs[name] = tt(t).detach().clone()
        return out
    cls.forward = f
    return orig

for li, layer in enumerate(mp.model.layers):
    hook(layer.input_layernorm, f"ln1_{li}")
    hook(layer.self_attn.o_proj, f"o_{li}")
    hook(layer.post_attention_layernorm, f"ln2_{li}")
    hook(layer.mlp, f"mlp_{li}")
    hook(layer.mlp.gate_proj, f"gate_{li}")
    hook(layer.self_attn.attn, f"attn_{li}")
_wrap(type(layer.self_attn.attn))
_wrap(type(layer.input_layernorm))
_wrap(type(layer.self_attn.o_proj))
_wrap(type(layer.post_attention_layernorm))
_wrap(type(layer.mlp))
_wrap(type(layer.mlp.gate_proj))

svc.register("E")
ENABLE[0] = True
nxt = m8.greedy_step(mp, svc, "E", ids_t, 0)
tok1 = int(nxt.argmax(-1))
nxt = m8.greedy_step(mp, svc, "E", _torch.tensor([tok1], dtype=_torch.int64), len(ids))
eag_logits = nxt.clone()
E_tbl = list(svc.tables["E"])
E_t0 = svc.seqlen["E"] - 1
E_attn = [(l.self_attn.attn._last_q4.clone(), l.self_attn.attn._last_k4.clone(),
           l.self_attn.attn._last_v4.clone(), l.self_attn.attn._last_out.clone())
          for l in mp.model.layers]

def d(a, b):
    return float((tt(a).float() - tt(b).float()).abs().max())

dec_buf = {}
def traced_run(name):
    seg = dec.coord.get(name)
    seg.replay() if seg.state == "READY" else dec._fns[name]()
    _ictx.sync_stream()
    _torch.cuda.synchronize()
    suffix = name.rsplit("_", 1)[1] if "_" in name else ""
    li = int(suffix) if suffix.isdigit() else None
    if name.startswith("ln1_"):
        dec_buf[name] = dec.ln1_t[li].clone()
    elif name.startswith("proj_"):
        dec_buf[name] = dec.v2_t[li].clone()
    elif name.startswith("pre_attn_"):
        dec_buf[name] = (dec.q_rope_t[li].clone(), dec.k_rope_t[li].clone())
    elif name.startswith("o_"):
        dec_buf[name] = dec.o_out[li].to_torch().clone()
        dec_buf[f"ao_{li}"] = dec.attn_out_t[li].clone()
    elif name.startswith("ln2_"):
        dec_buf[name] = dec.ln2_t[li].clone()
    elif name.startswith("mlpa_"):
        dec_buf[name] = dec.gate_t[li].clone()
    elif name.startswith("act_"):
        dec_buf[name] = dec.act_t[li].clone()
    elif name.startswith("mlpb_"):
        dec_buf[name] = dec.mlp_out[li].to_torch().clone()
        dec_buf[f"h_{li}"] = dec.h_t.clone()
dec._run = traced_run

svc.register("C")
ENABLE[0] = False
nxt = m8.greedy_step(mp, svc, "C", ids_t, 0)
ENABLE[0] = True

# instrument staging to record gather inputs + reference scores
rec = {}
orig_ea = dec._stage_attn
from vllm_compat_v3 import _scores_out
def ea(li):
    orig_ea(li)
    ctx = dec.svc.step_ctx
    pk, pv = dec.svc.layer_views(li)
    kh = pk[ctx["table"]].reshape(-1, dec.KV, dec.HD)
    vh = pv[ctx["table"]].reshape(-1, dec.KV, dec.HD)
    rec[li] = (kh.clone(), vh.clone(), int(ctx["t0"]),
               _scores_out(dec.q_rope_t[li], kh, vh, 1, ctx["t0"],
                           dec.H, dec.KV, dec.HD, dec.scale).clone(),
               dec.attn_out_t[li].clone())
dec._stage_attn = ea
lg = dec.step("C", tok1)
dec._stage_attn = orig_ea

# E reference gathers: E's ctx (still in svc.step_ctx? no — C overwrote it).
# Rebuild E gathers from E's table stored before release — instead we saved
# E ctx above? fallback: recompute reference out from E data captured at E
# step time via attn module's own pool access is lost; use rec[] vs _last_out
# of the E step (E_attn) and compare C vs E pool bytes positionally.
C_ctx = {"table": list(svc.tables["C"]), "t0": svc.seqlen["C"] - 1}
pk0, pv0 = svc.layer_views(0)
khE = pk0[E_tbl].reshape(-1, pk0.shape[-2], pk0.shape[-1])[:E_t0 + 1]
vhE = pv0[E_tbl].reshape(-1, pv0.shape[-2], pv0.shape[-1])[:E_t0 + 1]

print("ref keys sample:", sorted(refs.keys())[:8], "...", sorted(refs.keys())[-4:])
for li in range(nl):
    href = (tt(refs[f"res_ln2_{li}"]) + tt(refs[f"mlp_{li}"])).detach()
    q4, k4, v4, ao4 = E_attn[li]
    qb, kb = dec_buf[f"pre_attn_{li}"]
    khc, vhc, t0c, outc, aoc = rec[li]
    if li == 0:
        print(f"  refE-vs-Eout d={d(outc, ao4):.3e} (0 => same pool view)")
        print(f"  segAttn-vs-refE d={d(aoc, outc):.3e} "
              f"segAttn-vs-Eout d={d(aoc, ao4):.3e} "
              f"mask0={dec.mask_t[0,0,0,:7].tolist()}")
    print(f"L{li:02d} ln1 d={d(dec_buf[f'ln1_{li}'], refs[f'ln1_{li}']):.3e} "
          f"q d={d(qb, q4.reshape(1, -1)):.3e} "
          f"k d={d(kb, k4.reshape(1, -1)):.3e} "
          f"v d={d(dec_buf[f'proj_{li}'], v4.reshape(1, -1)):.3e} "
          f"attn d={d(aoc, ao4):.3e} "
          f"o d={d(dec_buf[f'o_{li}'], refs[f'o_{li}']):.3e} "
          f"ln2 d={d(dec_buf[f'ln2_{li}'], refs[f'ln2_{li}']):.3e} "
          f"mlp d={d(dec_buf[f'mlpb_{li}'], refs[f'mlp_{li}']):.3e} "
          f"h d={d(dec_buf[f'h_{li}'], href):.3e}")
print("logits d =", d(eag_logits, lg))
