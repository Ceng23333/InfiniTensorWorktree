"""M15 WA.0 debug 2 — end-to-end through AsyncLLMEngine (R2' shape, no
weights): print what the ModelRunner config actually holds."""
import torch  # FIRST: runtime link deps

from infinilm.llm import AsyncLLMEngine

e = AsyncLLMEngine(
    model_path="/private/zenghua/Qwen3-8B",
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
print("runner.attn_backend =", getattr(c, "attn_backend", "MISSING"))
print("runner.enable_paged_attn =", getattr(c, "enable_paged_attn", "MISSING"))
