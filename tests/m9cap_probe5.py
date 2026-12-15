import os
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
import torch as _torch
import torch.nn.functional as F
import infinitorch as it
from infinitorch import empty, from_torch
from infinicore.lib import _infinicore as C
from infinicore import context as _ctx

g = _torch.Generator(device="cpu").manual_seed(5)
gu_t = (_torch.randn(1, 2 * 4864, generator=g) * 2).to(_torch.bfloat16).cuda(0)
gu = from_torch(gu_t)
_ctx.retain_external(gu._prov.data, gu._prov.nbytes)
o = empty(1, 4864, dtype=it.dtype.bfloat16, device="mars:0")
C.silu_and_mul_(o._u, gu._u)
_ctx.sync_stream(); _torch.cuda.synchronize()
gate, up = gu_t[:, :4864], gu_t[:, 4864:]
ref = F.silu(gate) * up
print("silu_and_mul ic vs torch:",
      float((o.to_torch().float() - ref.float()).abs().max()))
print("bitwise:", _torch.equal(o.to_torch(), ref))
