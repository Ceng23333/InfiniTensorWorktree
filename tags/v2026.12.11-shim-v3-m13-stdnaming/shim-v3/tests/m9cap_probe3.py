#!/usr/bin/env python
"""Probe: ic matmul into ic-owned vs torch-owned output buffers."""
import os
import sys

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
import torch as _torch
import infinitorch as it
from infinitorch import from_torch, empty
from infinicore.lib import _infinicore as C
from infinicore import context as _ctx
from infinitorch.nn import functional as icF

g = _torch.Generator(device="cpu").manual_seed(7)
x_t = _torch.randn(1, 1024, generator=g).to(_torch.bfloat16).cuda(0)
w_t = _torch.randn(1024, 4096, generator=g).to(_torch.bfloat16).cuda(0)

x = from_torch(x_t)
w = from_torch(w_t)
_ctx.retain_external(w._prov.data, w._prov.nbytes)

# 1) ic-owned out
o1 = empty(1, 4096, dtype=it.dtype.bfloat16, device="mars:0")
C.matmul_(o1._u, x._u, w._u, 1.0)
# 2) torch-owned foreign out
o2_t = _torch.empty(1, 4096, dtype=_torch.bfloat16, device="cuda:0")
o2 = from_torch(o2_t)
_ctx.retain_external(o2._prov.data, o2._prov.nbytes)
C.matmul_(o2._u, x._u, w._u, 1.0)
# 3) shim functional.linear path (eager Linear)
o3 = icF.linear(x_t, w_t, None, weight_is_wT=True)
_ctx.sync_stream(); _torch.cuda.synchronize()

d = lambda a, b: float((a.float() - b.float()).abs().max())
print("ic_out  vs torch_out:", d(o1.to_torch(), o2_t))
print("ic_out  vs linear   :", d(o1.to_torch(), o3.to_torch()))
print("torch   vs linear   :", d(o2_t, o3.to_torch()))
# repeat GEMM twice into ic buffer to check determinism
C.matmul_(o1._u, x._u, w._u, 1.0)
_ctx.sync_stream(); _torch.cuda.synchronize()
print("ic_out repeat determinism:", d(o1.to_torch(), o2_t))
