#!/usr/bin/env python
"""ah_iter4b_stagecmp: pre-edit vs iter-4b decoders, layer-0 eager, stage by
stage — find the FIRST diverging buffer."""
import os, sys
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
os.environ.setdefault("HCCL_SOCKET_IFNAME", "eth0")
import importlib
import torch as _torch
import torch.nn.functional as _F

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
sys.path.insert(0, "/tmp")
import m8_vllm_paged as m8
pre = importlib.import_module("m9cap_pre")
post = importlib.import_module("m9_captured_paged")

MODEL = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-8B")
PROMPT = "The capital of France is"
mp, ms, svc, tok, cfg, engine = m8.build_all(MODEL, pool_source=m8.POOL_SRC)
ids = tok(PROMPT)["input_ids"]
svc.register("W")
nxt = m8.greedy_step(mp, svc, "W", _torch.tensor(ids, dtype=_torch.int64), 0)
tid = int(nxt.argmax(-1))
svc.register("V")
_ = m8.greedy_step(mp, svc, "V", _torch.tensor(ids, dtype=_torch.int64), 0)

dp = pre.CapturedPagedDecoder(mp, svc)
dm = post.CapturedPagedDecoder(mp, svc)


def stage(dec, tag, which):
    svc.begin_request("V", 1)
    dec._roll_req = "V"
    dec.tok_t.fill_(tid)
    dec.h_t.copy_(_F.embedding(dec.tok_t, dec._wemb))
    t = svc.seqlen["V"]
    dec.cos_step.copy_(dec.cos_tab[t:t + 1].view(1, 1, 1, dec.HD))
    dec.sin_step.copy_(dec.sin_tab[t:t + 1].view(1, 1, 1, dec.HD))
    _torch.mul(dec.sin_step, dec._negsign, out=dec._sin_neg_buf)
    F = dec._fns
    if which == "pre":
        steps = [("ln1", F["ln1_0"]), ("proj", F["proj_0"]),
                 ("pre_attn", F["pre_attn_0"])]
        poststeps = [("o", F["o_0"]), ("ln2", F["ln2_0"]),
                     ("mlpa", F["mlpa_0"]), ("act", F["act_0"]),
                     ("mlpb", F["mlpb_0"])]
    else:
        steps = [("ln1+proj+pre_attn", F["pre_0"])]
        poststeps = [("o+ln2+mlpa+act+mlpb", F["post_0"])]
    out = {}
    for nm, f in steps:
        f()
        _torch.cuda.synchronize()
        out[nm] = dict(ln1=dec.ln1_t[0].clone().float(),
                       q2=dec.q2_t[0].clone().float(),
                       k2=dec.k2_t[0].clone().float(),
                       v2=dec.v2_t[0].clone().float(),
                       q_rope=dec.q_rope_t[0].clone().float(),
                       k_rope=dec.k_rope_t[0].clone().float())
    dec._eager_attn(0)
    _torch.cuda.synchronize()
    out["attn"] = dict(attn_out=dec.attn_out_t[0].clone().float())
    for nm, f in poststeps:
        f()
        _torch.cuda.synchronize()
        out[nm] = dict(h=dec.h_t.clone().float(),
                       o_out=dec.o_out_t[0].clone().float(),
                       ln2=dec.ln2_t[0].clone().float(),
                       act=dec.act_t[0].clone().float(),
                       gate=dec.gate_t[0].clone().float(),
                       up=dec.up_t[0].clone().float(),
                       mlp_out=dec.mlp_out_t[0].clone().float())
    return out


P = stage(dp, "pre", "pre")
M = stage(dm, "post", "post")
# align keys: pre-edit steps split; modified merged — compare buffers by name
bufs = {}
for stage_name, snap in P.items():
    for b, v in snap.items():
        bufs[(stage_name, b)] = v
for stage_name, snap in M.items():
    for b, v in snap.items():
        for (ps, pb), pv in bufs.items():
            if pb == b:
                dd = float((pv - v).abs().max())
                if dd > 0:
                    print(f"DIFF {b}: pre-edit[{ps}] vs iter4b[{stage_name}] maxabs {dd}")
                    i = (pv.flatten() != v.flatten()).nonzero()[0].item()
                    print("   first mismatch idx", i, "pre:", pv.flatten()[i].item(),
                          "post:", v.flatten()[i].item())
print("done")
