"""M15 debug 7 — argument identity diagnostics for the InferEngine ctor."""
import torch  # FIRST: runtime link deps

import infinicore
import infinilm  # binds against the SWAPPED _infinilm (rebuilt)
import infinilm.cache.cache as cc
import infinilm.lib._infinilm as new
from infinilm.distributed import DistConfig

DT = infinicore.lib._infinicore.Device.Type
dist = DistConfig(4)
paged = cc.PagedKVCacheConfig(num_blocks=8, block_size=256, max_batch_size=1)
dev_type = DT(9)

print("dist._underlying      :", type(dist._underlying).__module__,
      type(dist._underlying).__name__)
print("  isinstance new.DistConfig:",
      isinstance(dist._underlying, new.DistConfig))
print("paged class           :", type(paged).__module__, type(paged).__name__)
print("  mro                 :", [c.__name__ for c in type(paged).__mro__])
print("  isinstance new.CacheConfig:",
      isinstance(paged, new.CacheConfig))
print("  new.CacheConfig is  :", type(new.CacheConfig).__module__,
      type(new.CacheConfig).__name__)
print("dev_type              :", type(dev_type).__module__,
      type(dev_type).__name__)
print("  isinstance C.Device.Type:",
      isinstance(dev_type, infinicore.lib._infinicore.Device.Type))

eng = new.InferEngine(
    '{"model_type":"qwen3"}', dist._underlying, dev_type,
    paged, False, "flash-attn", None, False, "async", False)
print("CROSS-MODULE CONSTRUCT OK")
