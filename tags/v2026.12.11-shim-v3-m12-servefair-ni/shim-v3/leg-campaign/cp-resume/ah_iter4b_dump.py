#!/usr/bin/env python
"""ah_iter4b_dump: dump layer-0 eager stage buffers (pre-edit or iter-4b per
M9CAP_MODULE) after a t=5-equivalent decode state, for offline compare."""
import os, sys
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
os.environ.setdefault("HCCL_SOCKET_IFNAME", "eth0")
import importlib
import torch as _torch
import torch.nn.functional as _F
import numpy as np

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
cand = importlib.import_module(os.environ.get("M9CAP_MODULE", "m9_captured_paged"))
TAG = os.environ.get("M9CAP_TAG", "x")

MODEL = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-8B")
PROMPT = "The capital of France is"
mp, ms, svc, tok, cfg, engine = m8.build_all(MODEL, pool_source=m8.POOL_SRC)
ids = tok(PROMPT)["input_ids"]
svc.register("W")
nxt = m8.greedy_step(mp, svc, "W", _torch.tensor(ids, dtype=_torch.int64), 0)
tid = int(nxt.argmax(-1))
svc.register("V")
_ = m8.greedy_step(mp, svc, "V", _torch.tensor(ids, dtype=_torch.int64), 0)
dec = cand.CapturedPagedDecoder(mp, svc)

svc.begin_request("V", 1)
dec._roll_req = "V"
dec.tok_t.fill_(tid)
dec.h_t.copy_(_F.embedding(dec.tok_t, dec._wemb))
t = svc.seqlen["V"]
dec.cos_step.copy_(dec.cos_tab[t:t + 1].view(1, 1, 1, dec.HD))
dec.sin_step.copy_(dec.sin_tab[t:t + 1].view(1, 1, 1, dec.HD))
_torch.mul(dec.sin_step, dec._negsign, out=dec._sin_neg_buf)
F = dec._fns
out = {}
layer_h = {}


def snap_pre():
    return dict(ln1=dec.ln1_t[0], q2=dec.q2_t[0], k2=dec.k2_t[0], v2=dec.v2_t[0],
                q_rope=dec.q_rope_t[0], k_rope=dec.k_rope_t[0])


def snap_post():
    return dict(o_out=dec.o_out_t[0], h=dec.h_t[0], ln2=dec.ln2_t[0],
                gate=dec.gate_t[0], up=dec.up_t[0], act=dec.act_t[0],
                mlp_out=dec.mlp_out_t[0])


if "ln1_0" in F:   # pre-edit granular
    F["ln1_0"](); out.update({f"ln1_{k}": v for k, v in snap_pre().items()})
    F["proj_0"](); out.update({f"proj_{k}": v for k, v in snap_pre().items()})
    F["pre_attn_0"](); out.update({f"pa_{k}": v for k, v in snap_pre().items()})
else:
    F["pre_0"](); out.update({f"pa_{k}": v for k, v in snap_pre().items()})
    out["pre_ln1"] = dec.ln1_t[0].clone()
    out["pre_q2"] = dec.q2_t[0].clone()
    out["pre_v2"] = dec.v2_t[0].clone()
dec._eager_attn(0)
_torch.cuda.synchronize()
out["attn_out"] = dec.attn_out_t[0].clone()
if "o_0" in F:
    oot = getattr(dec, "o_out_t", None) or [b.to_torch() for b in dec.o_out]
    mot = getattr(dec, "mlp_out_t", None) or [b.to_torch() for b in dec.mlp_out]
    F["o_0"](); out["o_h"] = dec.h_t[0].clone(); out["o_out"] = oot[0].clone()
    F["ln2_0"](); out["ln2"] = dec.ln2_t[0].clone()
    F["mlpa_0"](); out["gate"] = dec.gate_t[0].clone(); out["up"] = dec.up_t[0].clone()
    F["act_0"](); out["act"] = dec.act_t[0].clone()
    F["mlpb_0"](); out["mlp_out"] = mot[0].clone(); out["h_final"] = dec.h_t[0].clone()
else:
    F["post_0"]()
    out.update({f"post_{k}": v for k, v in snap_post().items()})
# full-step per-layer h dump
lh = {}
svc.begin_request("V", 1)
dec.tok_t.fill_(tid)
dec.h_t.copy_(_F.embedding(dec.tok_t, dec._wemb))
t = svc.seqlen["V"]
dec.cos_step.copy_(dec.cos_tab[t:t + 1].view(1, 1, 1, dec.HD))
dec.sin_step.copy_(dec.sin_tab[t:t + 1].view(1, 1, 1, dec.HD))
_torch.mul(dec.sin_step, dec._negsign, out=dec._sin_neg_buf)
for li in range(dec.L):
    if f"pre_{li}" in F:
        F[f"pre_{li}"]()
    else:
        F[f"ln1_{li}"](); F[f"proj_{li}"](); F[f"pre_attn_{li}"]()
    dec._eager_attn(li)
    if f"post_{li}" in F:
        F[f"post_{li}"]()
    else:
        F[f"o_{li}"](); F[f"ln2_{li}"](); F[f"mlpa_{li}"](); F[f"act_{li}"](); F[f"mlpb_{li}"]()
    _torch.cuda.synchronize()
    lh[str(li)] = dec.h_t[0].clone()
_torch.cuda.synchronize()
for k, v in lh.items():
    out[f"layer_h_{k}"] = v
np.savez(f"/tmp/ah4b_stages_{TAG}.npz",
         **{k: v.detach().float().cpu().numpy() for k, v in out.items()})
print("saved", TAG, "keys:", sorted(out))
