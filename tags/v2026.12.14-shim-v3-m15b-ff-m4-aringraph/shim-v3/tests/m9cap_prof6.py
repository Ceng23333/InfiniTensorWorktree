import os
import sys
import time

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
os.environ.setdefault("M9_IC_GEMM", "1")
import torch as _torch

WORKTREE = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
import m8_vllm_paged as m8
from m9_captured_paged import CapturedPagedDecoder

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

N = 20
orig = dec._eager_attn

def full(li):
    orig(li)
dec._eager_attn = full
t0 = time.perf_counter()
for _ in range(N):
    nxt = dec.step("P", int(nxt.argmax(-1)))
_torch.cuda.synchronize()
print(f"full            : {(time.perf_counter()-t0)/N*1e3:.2f} ms")

def append_only(li):
    ctx = dec.svc.step_ctx
    pk, pv = dec.svc.layer_views(li)
    b, o = ctx["slots"][0]
    pk[b, o] = dec.k_rope_t[li].view(1, dec.KV, dec.HD)[0]
    pv[b, o] = dec.v2_t[li].view(1, dec.KV, dec.HD)[0]
    dec.attn_out_t[li].copy_(dec.q_rope_t[li])
dec._eager_attn = append_only
t0 = time.perf_counter()
for _ in range(N):
    nxt = dec.step("P", int(nxt.argmax(-1)))
_torch.cuda.synchronize()
print(f"append+copy only: {(time.perf_counter()-t0)/N*1e3:.2f} ms")

def noop(li):
    pass
dec._eager_attn = noop
t0 = time.perf_counter()
for _ in range(N):
    nxt = dec.step("P", int(nxt.argmax(-1)))
_torch.cuda.synchronize()
print(f"no attention    : {(time.perf_counter()-t0)/N*1e3:.2f} ms")

# gather-only (append + gather, no scores)
def gather_only(li):
    ctx = dec.svc.step_ctx
    pk, pv = dec.svc.layer_views(li)
    b, o = ctx["slots"][0]
    pk[b, o] = dec.k_rope_t[li].view(1, dec.KV, dec.HD)[0]
    pv[b, o] = dec.v2_t[li].view(1, dec.KV, dec.HD)[0]
    t1 = ctx["t0"] + 1
    idx = dec._tbl_t[:len(ctx["table"])]
    kh = _torch.index_select(pk, 0, idx).reshape(-1, dec.KV, dec.HD)[:t1]
    vh = _torch.index_select(pv, 0, idx).reshape(-1, dec.KV, dec.HD)[:t1]
    dec.attn_out_t[li].copy_(kh.reshape(1, -1)[:, :dec.H * dec.HD])
dec._eager_attn = gather_only
t0 = time.perf_counter()
for _ in range(N):
    nxt = dec.step("P", int(nxt.argmax(-1)))
_torch.cuda.synchronize()
print(f"append+gather   : {(time.perf_counter()-t0)/N*1e3:.2f} ms")
dec._eager_attn = orig
