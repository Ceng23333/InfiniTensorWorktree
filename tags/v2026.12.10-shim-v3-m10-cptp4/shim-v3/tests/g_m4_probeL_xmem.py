"""PROBE L — cross-runtime memory visibility:
torch writes into ic-owned memory (via to_torch() view .copy_/fill_) — does an
ic kernel reading the same buffer see the written values?
Also the reverse (ic writes -> torch reads) as a control.
"""
import torch as real_torch
import infinitorch as it
from infinitorch import from_torch
from infinitorch.tensor import empty as ic_empty
from infinitorch.services.foreign_stream import foreign_stream_attach
from infinicore.lib import _infinicore as _C

foreign_stream_attach()

buf = ic_empty(1, 1024, dtype=it.dtype.bfloat16, device="mars:0")
out = ic_empty(1, 1024, dtype=it.dtype.bfloat16, device="mars:0")
tv = buf.to_torch()

# 1. torch write -> ic read?
tv.fill_(3.0)
print(f"[probeL] torch read-back after fill_(3.0): {tv.float().mean().item():.4f} (expect 3.0)")
_C.add_(out._u, buf._u, buf._u)
print(f"[probeL] ic add_(out,buf,buf) mean: {out.to_torch().float().mean().item():.4f} (expect 6.0)")

# 2. ic write -> torch read (control)
_C.mul_(buf._u, out._u, from_torch(real_torch.full((1, 1024), 0.5, dtype=real_torch.bfloat16, device="cuda"))._u)
print(f"[probeL] ic mul then torch read mean: {tv.float().mean().item():.4f} (expect 3.0)")

# 3. torch write into a FRESH ic buffer region, then ic matmul uses it
a = ic_empty(1, 8, dtype=it.dtype.bfloat16, device="mars:0")
w = ic_empty(8, 8, dtype=it.dtype.bfloat16, device="mars:0")
o = ic_empty(1, 8, dtype=it.dtype.bfloat16, device="mars:0")
av = a.to_torch()
wv = w.to_torch()
av.fill_(1.0)
wv.zero_()
wv[0, 0] = 2.0
_C.matmul_(o._u, a._u, w._u, 1.0)
r = o.to_torch().flatten()
print(f"[probeL] matmul after torch-writes: {r.float().tolist()[:4]} (expect [2,0,0,0])")

# 4. same but ic-writes (control)
_C.mul_(a._u, a._u, from_torch(real_torch.ones(1, 8, dtype=real_torch.bfloat16, device="cuda"))._u)
_C.matmul_(o._u, a._u, w._u, 1.0)
print(f"[probeL] matmul after ic-writes : {o.to_torch().flatten().float().tolist()[:4]} (expect [2,0,0,0])")

# 5. sync then re-read (stream visibility?)
try:
    from infinicore import context as _ctx
    _ctx.sync_stream()
    print(f"[probeL] after sync_stream: matmul-after-torch-writes re-check")
    av.fill_(1.0)
    _C.matmul_(o._u, a._u, w._u, 1.0)
    _ctx.sync_stream()
    print(f"[probeL] {o.to_torch().flatten().float().tolist()[:4]} (expect [2,0,0,0])")
except Exception as e:
    print(f"[probeL] sync variant failed: {e}")
