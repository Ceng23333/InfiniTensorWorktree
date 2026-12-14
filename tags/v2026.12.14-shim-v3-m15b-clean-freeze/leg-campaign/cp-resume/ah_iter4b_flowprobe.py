#!/usr/bin/env python
"""ah_iter4b_flowprobe: run modified decoder eager layer-0 in the real flow,
snapshotting h_t after EACH op of the post chain (replicating seg_post)."""
import os, sys, importlib
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
import torch as _torch
import torch.nn.functional as _F
import numpy as np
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
svc.begin_request("V", 1)
dec._roll_req = "V"
dec.tok_t.fill_(tid)
dec.h_t.copy_(_F.embedding(dec.tok_t, dec._wemb))
t = svc.seqlen["V"]
dec.cos_step.copy_(dec.cos_tab[t:t + 1].view(1, 1, 1, dec.HD))
dec.sin_step.copy_(dec.sin_tab[t:t + 1].view(1, 1, 1, dec.HD))
_torch.mul(dec.sin_step, dec._negsign, out=dec._sin_neg_buf)
li = 0
F = dec._fns
if "pre_0" in F:
    F["pre_0"]()
else:
    F["ln1_0"](); F["proj_0"](); F["pre_attn_0"]()
dec._eager_attn(0)
_torch.cuda.synchronize()
h_attn = dec.h_t[0].clone().float().cpu().numpy()
print("h after attn absmax", np.abs(h_attn).max())
if "post_0" in F:
    # replicate seg_post manually, snapshot after each op
    wo = dec._wo[li]; wd = dec._wd[li]
    _torch.matmul(dec.attn_out_t[li], wo, out=dec.o_out_t[li])
    _torch.cuda.synchronize()
    o_out_snap = dec.o_out_t[li].clone().float().cpu().numpy()
    dec.h_t.add_(dec.o_out_t[li])
    _torch.cuda.synchronize()
    h_o = dec.h_t[0].clone().float().cpu().numpy()
    print("o_out absmax", np.abs(o_out_snap).max(), "h after o absmax", np.abs(h_o).max(),
          "h increment == o_out:", float(np.abs(h_o - h_attn - o_out_snap).max()))
    F["ln2_0"]()
    _torch.cuda.synchronize()
    ln2_snap = dec.ln2_t[li].clone().float().cpu().numpy()
    print("ln2 absmax", np.abs(ln2_snap).max())
    _torch.matmul(dec.ln2_t[li], dec._wg[li], out=dec.gate_t[li])
    _torch.matmul(dec.ln2_t[li], dec._wu[li], out=dec.up_t[li])
    _F.silu(dec.gate_t[li]) * dec.up_t[li]
    h_pre = None
    _torch.matmul(dec.act_t[li], wd, out=dec.mlp_out_t[li])
    _torch.cuda.synchronize()
    mlp_snap = dec.mlp_out_t[li].clone().float().cpu().numpy()
    print("mlp_out absmax", np.abs(mlp_snap).max())
    dec.h_t.add_(dec.mlp_out_t[li])
    _torch.cuda.synchronize()
    h_fin = dec.h_t[0].clone().float().cpu().numpy()
    print("h final absmax", np.abs(h_fin).max(),
          "increment == mlp_out:", float(np.abs(h_fin - h_o - mlp_snap).max()))
else:
    oot = [b.to_torch() for b in dec.o_out]
    mot = [b.to_torch() for b in dec.mlp_out]
    F["o_0"](); _torch.cuda.synchronize()
    oo = oot[0].clone().float().cpu().numpy()
    h_o = dec.h_t[0].clone().float().cpu().numpy()
    print("o_out absmax", np.abs(oo).max())
    print("h after o absmax", np.abs(h_o).max(), "incr o:",
          float(np.abs(h_o - h_attn - oo).max()))
    F["ln2_0"](); F["mlpa_0"](); F["act_0"]()
    F["mlpb_0"](); _torch.cuda.synchronize()
    mm = mot[0].clone().float().cpu().numpy()
    h_fin = dec.h_t[0].clone().float().cpu().numpy()
    print("mlp_out absmax", np.abs(mm).max())
    print("h final absmax", np.abs(h_fin).max(), "incr mlp:",
          float(np.abs(h_fin - h_o - mm).max()))
