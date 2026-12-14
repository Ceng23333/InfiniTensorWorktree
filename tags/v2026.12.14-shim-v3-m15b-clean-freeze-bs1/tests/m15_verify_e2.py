"""M15 E2 live verification — post-swap check of the exposed callable."""
import torch  # FIRST: runtime link deps
import infinicore.ops as ops
from infinicore.lib import _infinicore as C

print("live _infinicore.mha_kvcache:", hasattr(C, "mha_kvcache"))
print("live _infinicore.mha_kvcache_:", hasattr(C, "mha_kvcache_"))
print("ops.mha_kvcache:", hasattr(ops, "mha_kvcache"))
print("ops.mha_kvcache_:", hasattr(ops, "mha_kvcache_"))
names = ("matmul", "linear", "rms_norm", "embedding", "rope", "causal_softmax",
         "silu_and_mul", "random_sample")
print("ops sanity:", {n: hasattr(ops, n) for n in names})
print("M15_E2_LIVE_OK" if all([
    hasattr(C, "mha_kvcache"), hasattr(C, "mha_kvcache_"),
    hasattr(ops, "mha_kvcache")]) else "M15_E2_LIVE_FAIL")
