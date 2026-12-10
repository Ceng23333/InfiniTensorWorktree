import os
import sys
import time

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
import torch as _torch
import torch.nn.functional as _F

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
from m9_captured_paged import CapturedPagedDecoder
from infinicore import context as _ictx

mp, ms, svc, tok, cfg, engine = m8.build_all("/private/zenghua/Qwen3-0.6B",
                                             pool_source=m8.POOL_SRC)
dec = CapturedPagedDecoder(mp, svc)
dec.capture()
_torch.cuda.synchronize()
ids = tok("The quick brown fox jumps over the lazy dog near the river.")["input_ids"]
svc.register("P")
nxt = m8.greedy_step(mp, svc, "P", _torch.tensor(ids, dtype=_torch.int64), 0)
for _ in range(3):
    nxt = dec.step("P", int(nxt.argmax(-1)))

N = 50
li = 0
pk, pv = svc.layer_views(li)
ctx = svc.step_ctx
b, o = ctx["slots"][0]
table = ctx["table"]
t1 = ctx["t0"] + 1
kv, hd, H = dec.KV, dec.HD, dec.H

def timeit(name, fn):
    fn()
    _torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        fn()
    _torch.cuda.synchronize()
    print(f"{name:24s}: {(time.perf_counter()-t0)/N*1e3:7.3f} ms")

timeit("append_k", lambda: pk.__setitem__((b, o), dec.k_rope_t[li].view(1, kv, hd)[0]))
timeit("gather", lambda: pk[table])
timeit("gather+reshape+slice", lambda: pk[table].reshape(-1, kv, hd)[:t1])
kh = pk[table].reshape(-1, kv, hd)[:t1]
vh = pv[table].reshape(-1, kv, hd)[:t1]
timeit("expand-materialize-k", lambda: kh.view(1, t1, kv, hd).transpose(1, 2)[:, :, None]
       .expand(1, kv, H // kv, t1, hd).reshape(1, H, t1, hd))
kr = kh.view(1, t1, kv, hd).transpose(1, 2)[:, :, None] \
    .expand(1, kv, H // kv, t1, hd).reshape(1, H, t1, hd)
vr = vh.view(1, t1, kv, hd).transpose(1, 2)[:, :, None] \
    .expand(1, kv, H // kv, t1, hd).reshape(1, H, t1, hd)
qs = dec.q_rope_t[li].view(1, 1, H, hd).transpose(1, 2)
timeit("QK matmul", lambda: _torch.matmul(qs, kr.transpose(2, 3)))
sc = _torch.matmul(qs, kr.transpose(2, 3)) * dec.scale
timeit("softmax+cast", lambda: _F.softmax(sc, dim=-1, dtype=_torch.float32).to(qs.dtype))
p = _F.softmax(sc, dim=-1, dtype=_torch.float32).to(qs.dtype)
timeit("PV matmul", lambda: _torch.matmul(p, vr))
ao = _torch.matmul(p, vr)
timeit("copy_out", lambda: dec.attn_out_t[li].copy_(ao.reshape(1, H * hd)))
# candidate faster gather: index_select with prebuilt index tensor
tbl = _torch.tensor(table, dtype=_torch.int64, device="cuda:0")
timeit("index_select(prebuilt idx)", lambda: _torch.index_select(pk, 0, tbl))
