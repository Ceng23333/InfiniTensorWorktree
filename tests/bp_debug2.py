#!/usr/bin/env python
"""BP debug probe 2: static vs paged first-token sanity on Qwen3-8B."""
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

TOK = AutoTokenizer.from_pretrained(MODEL_DIR)
msg = TOK.apply_chat_template([{"role": "user", "content": "What is 17+26? Answer with the number only."}],
                              tokenize=False, add_generation_prompt=True)


def build(mode):
    from infinilm.cache.cache import StaticKVCacheConfig
    if mode == "static":
        cc, ab = StaticKVCacheConfig(max_batch_size=1, max_cache_len=4096), "default"
    else:
        cc, ab = PagedKVCacheConfig(num_blocks=64, block_size=256, max_batch_size=1), "flash-attn"
    e = InferEngine(model_path=MODEL_DIR, device=ic.device("mars", 0),
                    distributed_config=DistConfig(1), cache_config=cc,
                    enable_graph_compiling=False, attention_backend=ab,
                    weight_load_mode="sync")
    load_model_state_dict_by_file(e, MODEL_DIR, dtype=e.dtype)
    ic.sync_device()
    return e


def gen(engine, prompt, n=24):
    ids = TOK(prompt)["input_ids"]
    inp = ic.from_list([ids], dtype=ic.int64)
    gc = GenerationConfig(max_new_tokens=n, temperature=1.0, top_k=1, top_p=1.0,
                          eos_token_id=[151645, 151643], stop_on_eos=True)
    out = engine.generate(input_ids=inp, generation_config=gc)
    return [int(t.to_numpy()[0]) for t in out]


for mode in ["static", "paged"]:
    t0 = time.perf_counter()
    try:
        e = build(mode)
        print(f"[{mode}] build {time.perf_counter()-t0:.0f}s", flush=True)
        toks = gen(e, msg)
        print(f"[{mode}] TEXT: {TOK.decode(toks)!r}", flush=True)
        toks2 = gen(e, "1+1=", 8)
        print(f"[{mode}] RAW: {TOK.decode(toks2)!r}", flush=True)
        del e
    except Exception as ex:
        import traceback
        traceback.print_exc()
        print(f"[{mode}] FAILED: {ex}", flush=True)
print("BP_DEBUG2_DONE")
