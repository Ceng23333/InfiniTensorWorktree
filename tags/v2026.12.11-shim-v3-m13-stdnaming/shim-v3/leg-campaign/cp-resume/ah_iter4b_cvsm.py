#!/usr/bin/env python
"""ah_iter4b_closure_vs_manual: run modified post_0 closure, then reset and
replicate ops manually; compare h after each stage."""
import os, sys, importlib
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
import torch as _torch
import torch.nn.functional as _F
WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
cand = importlib.import_module(os.environ.get("M9CAP_MODULE", "m9_captured_paged"))
mp, ms, svc, tok, cfg, engine = m8.build_all("/private/zenghua/Qwen3-8B",
                                             pool_source=m8.POOL_SRC)
ids = tok("The capital of France is")["input_ids"]
svc.register("W")
nxt = m8.greedy_step(mp, svc, "W", _torch.tensor(ids, dtype=_torch.int64), 0)
tid = int(nxt.argmax(-1))
svc.register("V")
_ = m8.greedy_step(mp, svc, "V", _torch.tensor(ids, dtype=_torch.int64), 0)
dec = cand.CapturedPagedDecoder(mp, svc)
F = dec._fns
li = 0


def setup():
    svc.begin_request("V", 1)
    dec._roll_req = "V"
    dec.tok_t.fill_(tid)
    dec.h_t.copy_(_F.embedding(dec.tok_t, dec._wemb))
    t = svc.seqlen["V"]
    dec.cos_step.copy_(dec.cos_tab[t:t + 1].view(1, 1, 1, dec.HD))
    dec.sin_step.copy_(dec.sin_tab[t:t + 1].view(1, 1, 1, dec.HD))
    _torch.mul(dec.sin_step, dec._negsign, out=dec._sin_neg_buf)


setup()
F["pre_0"]()
dec._eager_attn(li)
_torch.cuda.synchronize()
attn_ref = dec.attn_out_t[li].clone()
h_ref = dec.h_t[0].clone()
F["post_0"]()
_torch.cuda.synchronize()
h_clos = dec.h_t[0].clone().float()
print("closure post h absmax", float(h_clos.abs().max()))

# parts run: find garbage op
setup()
F["pre_0"]()
dec._eager_attn(li)
_torch.cuda.synchronize()
P = dec._parts
P[f"o_{li}"](); _torch.cuda.synchronize()
print("parts: h after o absmax", float(dec.h_t[0].float().abs().max()))
P[f"ln2_{li}"](); P[f"mlpa_{li}"](); P[f"act_{li}"](); P[f"mlpb_{li}"]()
_torch.cuda.synchronize()
print("parts: h final absmax", float(dec.h_t[0].float().abs().max()), "(expect 6.78)")

setup()
F["pre_0"]()
dec._eager_attn(li)
_torch.cuda.synchronize()
print("attn reproducible:", float((dec.attn_out_t[li] - attn_ref).abs().max()),
      "h:", float((dec.h_t[0] - h_ref).abs().max()))
wo = dec._wo[li]; wd = dec._wd[li]
_torch.matmul(dec.attn_out_t[li], wo, out=dec.o_out_t[li])
dec.h_t.add_(dec.o_out_t[li])
_torch.cuda.synchronize()
h_o = dec.h_t[0].clone().float()
dec._fns_ln2 = None
# reuse dec's own ln2/mlpa/act code via small local copies
eps = dec.cfg.rms_norm_eps
w = dec._wln2[li]
xf = dec.h_t.float()
out = w * (xf * _torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(_torch.bfloat16)
dec.ln2_t[li].copy_(out)
_torch.matmul(dec.ln2_t[li], dec._wg[li], out=dec.gate_t[li])
_torch.matmul(dec.ln2_t[li], dec._wu[li], out=dec.up_t[li])
hh = _F.silu(dec.gate_t[li]) * dec.up_t[li]
dec.act_t[li].copy_(hh)
_torch.matmul(dec.act_t[li], wd, out=dec.mlp_out_t[li])
dec.h_t.add_(dec.mlp_out_t[li])
_torch.cuda.synchronize()
h_man = dec.h_t[0].clone().float()
print("manual post h absmax", float(h_man.abs().max()))
print("closure vs manual h diff:", float((h_clos - h_man).abs().max()))
