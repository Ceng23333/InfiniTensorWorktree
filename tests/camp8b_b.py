"""CAMPAIGN 8B arm B — native InfiniLM, TP1, static cache. Usage: camp8b_b.py <out.json>"""
import json
import os
import sys
import time

MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
NEW = int(os.environ.get("CAMP_NEW", "32"))
PROMPT = "The capital of France is"
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/camp8b_b.json"

results = {"model": MODEL_DIR, "new_tokens": NEW, "prompt": PROMPT, "arms": {}}
from infinilm.llm import LLM
from infinilm.llm.sampling_params import SamplingParams

lm = LLM(model_path=MODEL_DIR, device=os.environ.get("INFINILM_DEV", "mars"), tensor_parallel_size=1,
         pipeline_parallel_size=1, max_batch_size=1, max_tokens=NEW,
         temperature=1.0, top_k=1, top_p=1.0, enable_graph=False,
         cache_type="static", max_cache_len=64 + NEW + 8, skip_load=False,
         weight_load_mode="async")
sp = SamplingParams(max_tokens=NEW)
t = time.perf_counter()
outs = lm.generate(prompts=[PROMPT], sampling_params=sp, use_tqdm=False)
dt = time.perf_counter() - t
lm.close()
o = outs[0]
ntok = len(o.outputs[0].token_ids)
results["arms"]["B_native_infinilm"] = {
    "ms_tok_total_incl_prefill": round(dt / max(1, ntok) * 1e3, 1),
    "tokens": o.outputs[0].token_ids,
    "text": o.outputs[0].text,
}
print(f"[camp8b] B done: {ntok} tokens, {dt:.1f}s")
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(results, open(OUT, "w"), indent=1, default=str)
