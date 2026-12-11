import os
import sys

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
os.environ["M9CAP_EAGER"] = "ln1,proj,pre_attn,o,ln2,mlpa,act,mlpb,lnf,lmh,attn"

import torch as _torch
import torch.nn.functional as _F

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
from m9_captured_paged import CapturedPagedDecoder
from vllm_compat_v3 import _scores_out

mp, ms, svc, tok, cfg, engine = m8.build_all("/private/zenghua/Qwen3-0.6B",
                                             pool_source=m8.POOL_SRC)
dec = CapturedPagedDecoder(mp, svc, partial=True)
ids = tok("The capital of France is")["input_ids"]
ids_t = _torch.tensor(ids, dtype=_torch.int64)
svc.register("C")
nxt = m8.greedy_step(mp, svc, "C", ids_t, 0)
lg = dec.step("C", int(nxt.argmax(-1)))

li = 0
q_rope = dec.q_rope_t[li]
kbuf, vbuf, mask = dec.kbuf_t[li], dec.vbuf_t[li], dec.mask_t
H, KV, HD, MAXL, scale = dec.H, dec.KV, dec.HD, dec.MAXL, dec.scale
rep = H // KV
ctx = svc.step_ctx
pk, pv = svc.layer_views(li)
kh = pk[ctx["table"]].reshape(-1, KV, HD)
vh = pv[ctx["table"]].reshape(-1, KV, HD)
t0 = ctx["t0"]
t1 = t0 + 1
dd = lambda a, b: float((a.float() - b.float()).abs().max())

kr = kbuf[:, :, None, :, :].expand(1, KV, rep, MAXL, HD).reshape(1, H, MAXL, HD)
vr = vbuf[:, :, None, :, :].expand(1, KV, rep, MAXL, HD).reshape(1, H, MAXL, HD)
sc = _torch.matmul(q_rope.view(1, H, 1, HD), kr.transpose(2, 3)) * scale + mask
p = _F.softmax(sc, dim=-1, dtype=_torch.float32).to(q_rope.dtype)
ao = _torch.matmul(p, vr)

# reference pipeline, exact shapes
ref = _scores_out(q_rope, kh, vh, 1, t0, H, KV, HD, scale)

# stage bisect
krep = kh[:t1].view(1, KV, t1, HD)[:, :, None].expand(1, KV, rep, t1, HD).reshape(1, H, t1, HD)
sc_r = _torch.matmul(q_rope.view(1, H, 1, HD), krep.transpose(2, 3)) * scale
print("sc[valid] padded vs exact:", dd(sc[..., :t1], sc_r))
pm = _F.softmax(sc_r, dim=-1, dtype=_torch.float32).to(q_rope.dtype)
print("p[valid] padded vs exact:", dd(p[..., :t1], pm))
vrep = vh[:t1].view(1, KV, t1, HD)[:, :, None].expand(1, KV, rep, t1, HD).reshape(1, H, t1, HD)
ao_r = _torch.matmul(pm, vrep)
print("ao padded vs exact:", dd(ao.reshape(1, H, HD), ao_r))
print("ao exact vs ref:", dd(ao_r.reshape(1, -1), ref))
print("pad p zero check:", float(p[..., t1:].float().abs().max()))
