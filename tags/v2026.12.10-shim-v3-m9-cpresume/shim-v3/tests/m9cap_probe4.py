import os
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
import torch as _torch
import infinitorch as it
from infinitorch import empty, from_torch
from infinicore.lib import _infinicore as C
from infinicore import context as _ctx

g = _torch.Generator(device="cpu").manual_seed(11)
x_t = (_torch.randn(1, 1024, generator=g) * 3).to(_torch.bfloat16).cuda(0)
w_t = (_torch.randn(1024, generator=g) * 2).to(_torch.bfloat16).cuda(0)
r_t = (_torch.randn(1, 1024, generator=g) * 3).to(_torch.bfloat16).cuda(0)
x = from_torch(x_t); w = from_torch(w_t); r = from_torch(r_t)
_ctx.retain_external(x._prov.data, x._prov.nbytes)
_ctx.retain_external(w._prov.data, w._prov.nbytes)
_ctx.retain_external(r._prov.data, r._prov.nbytes)

def d(a, b):
    return float((a.float() - b.float()).abs().max())

# rms_norm: ic vs compat RMSNorm torch chain
o = empty(1, 1024, dtype=it.dtype.bfloat16, device="mars:0")
C.rms_norm_(o._u, x._u, w._u, 1e-6)
xf = x_t.float()
tref = w_t * (xf * _torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(_torch.bfloat16)
_ctx.sync_stream(); _torch.cuda.synchronize()
print("rms_norm ic vs torch:", d(o.to_torch(), tref))

# add: ic vs torch
o2 = empty(1, 1024, dtype=it.dtype.bfloat16, device="mars:0")
C.add_(o2._u, x._u, r._u)
_ctx.sync_stream(); _torch.cuda.synchronize()
print("add ic vs torch:", d(o2.to_torch(), x_t + r_t))

# padded softmax bitwise check: softmax over L with -inf pad vs over L
_torch.manual_seed(3)
sc = _torch.randn(1, 16, 1, 37, device="cuda:0", dtype=_torch.bfloat16).float()
full = _torch.full((1, 16, 1, 64), float("-inf"), device="cuda:0")
full[..., :37] = sc
import torch.nn.functional as F
a = F.softmax(sc, dim=-1, dtype=_torch.float32)
b = F.softmax(full, dim=-1, dtype=_torch.float32)[..., :37]
print("padded softmax bitwise:", _torch.equal(a, b))
