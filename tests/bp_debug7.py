#!/usr/bin/env python
"""BP debug probe 7: paged engine, v1 scheduler + chunked prefill (chunk=1)."""
import os, time
os.environ["INFINI_PREFILL_CHUNKED"] = "1"
os.environ["INFINI_V1_SCHEDULER"] = "1"
os.environ["INFINI_MAX_NUM_BATCHED_TOKENS"] = "1"
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
import infinicore as ic
from infinilm.infer_engine import InferEngine, GenerationConfig
from infinilm.cache.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.modeling_utils import load_model_state_dict_by_file
from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained(MODEL_DIR)
msg = TOK.apply_chat_template([{"role": "user", "content": "What is 17+26? Answer with the number only."}],
                              tokenize=False, add_generation_prompt=True)
PROMPTS = {
    "one_tok": TOK("Hello")["input_ids"],
    "multi_tok": TOK("1+1=")["input_ids"],
    "chat": TOK(msg)["input_ids"],
}
t0 = time.perf_counter()
e = InferEngine(model_path=MODEL_DIR, device=ic.device("mars", 0),
                distributed_config=DistConfig(1),
                cache_config=PagedKVCacheConfig(num_blocks=64, block_size=256, max_batch_size=1),
                enable_graph_compiling=False, attention_backend="flash-attn",
                weight_load_mode="sync")
load_model_state_dict_by_file(e, MODEL_DIR, dtype=e.dtype)
ic.sync_device()
print(f"build {time.perf_counter()-t0:.0f}s", flush=True)

def gen(ids, n):
    gc = GenerationConfig(max_new_tokens=n, temperature=1.0, top_k=1, top_p=1.0,
                          eos_token_id=[151645, 151643], stop_on_eos=True)
    out = e.generate(input_ids=ic.from_list([list(ids)], dtype=ic.int64), generation_config=gc)
    return [int(t.to_numpy()[0]) for t in out]

for name, ids in PROMPTS.items():
    toks = gen(ids, 12)
    print(f"[v1chunk1-paged] {name} GEN: {toks}", flush=True)
    print(f"[v1chunk1-paged] {name} TXT: {TOK.decode(toks)!r}", flush=True)
print("BP_DEBUG7_DONE")
