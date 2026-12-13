#!/usr/bin/env python
"""BP debug probe: build native paged engine, try greedy gen on 3 prompts."""
import os, sys, time
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
import torch as _t
import infinicore as ic
from infinilm.infer_engine import InferEngine, GenerationConfig
from infinilm.cache.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.modeling_utils import load_model_state_dict_by_file
from transformers import AutoTokenizer

t0 = time.perf_counter()
TOK = AutoTokenizer.from_pretrained(MODEL_DIR)
engine = InferEngine(model_path=MODEL_DIR, device=ic.device("mars", 0),
                     distributed_config=DistConfig(1),
                     cache_config=PagedKVCacheConfig(num_blocks=64, block_size=256, max_batch_size=1),
                     enable_graph_compiling=False, attention_backend="default")
load_model_state_dict_by_file(engine, MODEL_DIR, dtype=engine.dtype)
ic.sync_device()
print(f"build {time.perf_counter()-t0:.0f}s", flush=True)

prompts = ["1+1=",
           TOK.apply_chat_template([{"role": "user", "content": "What is 17+26? Answer with the number only."}],
                                   tokenize=False, add_generation_prompt=True)]
for p in prompts:
    ids = TOK(p)["input_ids"]
    inp = ic.from_list([ids], dtype=ic.int64)
    gc = GenerationConfig(max_new_tokens=32, temperature=1.0, top_k=1, top_p=1.0,
                          eos_token_id=[151645, 151643], stop_on_eos=True)
    out = engine.generate(input_ids=inp, generation_config=gc)
    toks = [int(t.to_numpy()[0]) for t in out]
    print("PROMPT:", repr(p[-60:]))
    print("TOKENS:", toks)
    print("TEXT:", repr(TOK.decode(toks)), flush=True)
print("BP_DEBUG_DONE")
