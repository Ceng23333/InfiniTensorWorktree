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

N = 20
# (a) full step
t0 = time.perf_counter()
for _ in range(N):
    nxt = dec.step("P", int(nxt.argmax(-1)))
_torch.cuda.synchronize()
print(f"full step        : {(time.perf_counter()-t0)/N*1e3:.2f} ms")

# (b) attention stubbed (replays + staging only)
orig = dec._eager_attn
dec._eager_attn = lambda li: None
t0 = time.perf_counter()
for _ in range(N):
    nxt = dec.step("P", int(nxt.argmax(-1)))
_torch.cuda.synchronize()
print(f"no-attention step: {(time.perf_counter()-t0)/N*1e3:.2f} ms")
dec._eager_attn = orig

# (c) replay-only timing
names = [f"{p}_{li}" for li in range(dec.L)
         for p in ("ln1", "proj", "pre_attn", "o", "ln2", "mlpa", "act", "mlpb")]
t0 = time.perf_counter()
for _ in range(N):
    for n in names:
        dec.coord.get(n).replay()
    dec.coord.get("lnf").replay(); dec.coord.get("lmh").replay()
_ictx.sync_stream(); _torch.cuda.synchronize()
print(f"226 raw replays  : {(time.perf_counter()-t0)/N*1e3:.2f} ms")

# (d) eager-attention only
t0 = time.perf_counter()
for _ in range(N):
    for li in range(dec.L):
        orig(li)
_ictx.sync_stream(); _torch.cuda.synchronize()
print(f"28 eager attn    : {(time.perf_counter()-t0)/N*1e3:.2f} ms")

# (e) one replay pair micro
t0 = time.perf_counter()
for _ in range(N * 28):
    dec.coord.get("proj_0").replay()
_ictx.sync_stream(); _torch.cuda.synchronize()
print(f"per ic replay    : {(time.perf_counter()-t0)/(N*28)*1e3:.3f} ms")
t0 = time.perf_counter()
for _ in range(N * 28):
    dec.coord.get("ln1_0").replay()
_torch.cuda.synchronize()
print(f"per torch replay : {(time.perf_counter()-t0)/(N*28)*1e3:.3f} ms")
