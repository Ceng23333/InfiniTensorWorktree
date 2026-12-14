"""CAMPAIGN 32B Arm B — native InfiniLM engine, greedy 16 tokens."""
import json
import os
import sys
import time

MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-32B")
NEW = 16
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/camp32_b.json"
PROMPT = "The capital of France is"

from infinilm.llm import LLM
from infinilm.llm.sampling_params import SamplingParams

lm = LLM(model_path=MODEL_DIR, device=os.environ.get("INFINILM_DEV", "mars"),
         tensor_parallel_size=int(os.environ.get("TP", "2")), pipeline_parallel_size=1, max_batch_size=1,
         max_tokens=NEW, temperature=1.0, top_k=1, top_p=1.0, enable_graph=False,
         cache_type="static", max_cache_len=64, skip_load=False,
         weight_load_mode="async")
sp = SamplingParams(max_tokens=NEW)
t = time.perf_counter()
outs = lm.generate(prompts=[PROMPT], sampling_params=sp, use_tqdm=False)
dt = time.perf_counter() - t
lm.close()
o = outs[0]
ntok = len(o.outputs[0].token_ids)
res = {
    "arm": "B_native_infinilm",
    "ms_tok_total_incl_prefill": round(dt / max(1, ntok) * 1e3, 1),
    "tokens": o.outputs[0].token_ids,
    "text": o.outputs[0].text,
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("[camp32-B]", json.dumps({k: res[k] for k in ("ms_tok_total_incl_prefill",)}))
