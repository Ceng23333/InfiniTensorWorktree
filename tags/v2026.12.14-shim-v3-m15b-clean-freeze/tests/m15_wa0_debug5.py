"""M15 debug 5 — identify the exact Type registrations and construct the
expected one by value."""
import torch  # FIRST: runtime link deps

import infinicore
import infinilm  # deployed python binds against the SWAPPED modules
import infinilm.cache.cache as cc
import infinilm.lib._infinilm as new
from infinilm.distributed import DistConfig

t = infinicore.device("mars", 0)._underlying.type
print("instance type module :", type(t).__module__)
print("instance type qualname:", getattr(type(t), "__qualname__", "?"))
print("instance repr        :", repr(t))

DT = getattr(infinicore.lib._infinicore.Device, "Type", None)
print("ic Device.Type exists:", DT is not None)
if DT is not None:
    print("  qualname:", getattr(DT, "__qualname__", "?"))
    candidate = DT(9)
    print("  DT(9) =", repr(candidate))

dist = DistConfig(4)
paged = cc.PagedKVCacheConfig(num_blocks=8, block_size=256, max_batch_size=1)
eng = new.InferEngine(
    '{"model_type":"qwen3"}', dist._underlying,
    (DT(9) if DT is not None else t),
    paged, False, "flash-attn", None, False, "async", False)
print("CROSS-MODULE CONSTRUCT OK:", type(eng).__module__, type(eng).__name__)
