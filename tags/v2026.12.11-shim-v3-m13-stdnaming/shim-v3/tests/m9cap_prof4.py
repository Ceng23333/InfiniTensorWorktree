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

acc = {}
N = 10
def tick(k, t0):
    acc[k] = acc.get(k, 0.0) + (time.perf_counter() - t0)

orig = dec._eager_attn
def ea(li):
    svc2 = dec.svc
    ctx = svc2.step_ctx
    pk, pv = svc2.layer_views(li)
    b, o = ctx["slots"][0]
    t1 = ctx["t0"] + 1
    table = ctx["table"]
    kv, hd, H = dec.KV, dec.HD, dec.H
    t0 = time.perf_counter()
    pk[b, o] = dec.k_rope_t[li].view(1, kv, hd)[0]
    pv[b, o] = dec.v2_t[li].view(1, kv, hd)[0]
    tick("a_append", t0)
    t0 = time.perf_counter()
    kh = pk[table].reshape(-1, kv, hd)[:t1]
    vh = pv[table].reshape(-1, kv, hd)[:t1]
    tick("a_gather", t0)
    t0 = time.perf_counter()
    qs = dec.q_rope_t[li].view(1, 1, H, hd).transpose(1, 2)
    kr = kh.view(1, t1, kv, hd).transpose(1, 2)[:, :, None] \
        .expand(1, kv, H // kv, t1, hd).reshape(1, H, t1, hd)
    vr = vh.view(1, t1, kv, hd).transpose(1, 2)[:, :, None] \
        .expand(1, kv, H // kv, t1, hd).reshape(1, H, t1, hd)
    tick("a_expand", t0)
    t0 = time.perf_counter()
    sc = _torch.matmul(qs, kr.transpose(2, 3)) * dec.scale
    tick("a_qk", t0)
    t0 = time.perf_counter()
    p = _F.softmax(sc, dim=-1, dtype=_torch.float32).to(qs.dtype)
    tick("a_softmax", t0)
    t0 = time.perf_counter()
    ao = _torch.matmul(p, vr)
    tick("a_pv", t0)
    t0 = time.perf_counter()
    dec.attn_out_t[li].copy_(ao.reshape(1, H * hd))
    tick("a_copy", t0)
dec._eager_attn = ea

for it in range(N):
    nxt = dec.step("P", int(nxt.argmax(-1)))
    _torch.cuda.synchronize()

for k, v in sorted(acc.items()):
    print(f"{k:12s}: {v / N * 1e3:7.3f} ms/step  ({v / N / 28 * 1e3:6.3f} ms/layer)")
