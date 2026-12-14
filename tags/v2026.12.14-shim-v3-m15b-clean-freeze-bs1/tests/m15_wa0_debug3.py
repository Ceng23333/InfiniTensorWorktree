"""M15 WA.0 debug 3 — AsyncLLMEngine with the EXACT R2' args (mars, bf16,
TP4 paged native skip_load)."""
import torch  # FIRST: runtime link deps

from infinilm.llm import AsyncLLMEngine

e = AsyncLLMEngine(
    model_path="/private/zenghua/Qwen3-8B",
    device="mars",
    dtype="bfloat16",
    tensor_parallel_size=4,
    cache_type="paged",
    num_blocks=512,
    block_size=256,
    max_batch_size=1,
    enable_graph=False,
    model_backend="native",
    skip_load=True,
)
c = e.engine.model_runner.config
print("runner.cache_type =", c.cache_type)
print("runner.tensor_parallel_size =", c.tensor_parallel_size)
print("runner.model_backend =", getattr(c, "model_backend", "MISSING"))
print("runner.attn_backend =", c.attn_backend)
print("M15_DEBUG3_CONSTRUCT_OK")
