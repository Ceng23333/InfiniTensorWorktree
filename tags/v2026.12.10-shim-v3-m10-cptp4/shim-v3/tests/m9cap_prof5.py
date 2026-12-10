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
ids = tok("The quick brown fox jumps.")["input_ids"]
svc.register("P")
nxt = m8.greedy_step(mp, svc, "P", _torch.tensor(ids, dtype=_torch.int64), 0)
for _ in range(3):
    nxt = dec.step("P", int(nxt.argmax(-1)))
_torch.cuda.synchronize()

q = dec.q_rope_t[0].view(1, 1, dec.H, dec.HD).transpose(1, 2)
k = _torch.randn(1, dec.H, 200, dec.HD, device="cuda:0",
                 dtype=_torch.bfloat16).transpose(2, 3)
N = 200
t0 = time.perf_counter()
for _ in range(N):
    _torch.matmul(q, k)
_torch.cuda.synchronize()
mm = (time.perf_counter() - t0) / N * 1e3
t0 = time.perf_counter()
for _ in range(N):
    dec.coord.get("proj_0").replay()
from infinicore import context as _ictx
_ictx.sync_stream(); _torch.cuda.synchronize()
rp = (time.perf_counter() - t0) / N * 1e3
t0 = time.perf_counter()
for _ in range(N):
    dec.coord.get("proj_0").replay()
    _torch.matmul(q, k)
_ictx.sync_stream(); _torch.cuda.synchronize()
mix = (time.perf_counter() - t0) / N * 1e3
print(f"matmul alone : {mm:.3f} ms")
print(f"replay alone : {rp:.3f} ms")
print(f"interleaved  : {mix:.3f} ms  (penalty {mix - mm - rp:.3f} ms per pair)")
