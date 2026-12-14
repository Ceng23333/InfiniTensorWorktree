#!/usr/bin/env python
"""BP debug probe 4: separate prefill (mha_varlen) vs decode (mha_kvcache) paths.

1-token prompt -> token 1 comes from the decode path (mha_kvcache).
Multi-token prompt -> token 1 comes from the prefill path (mha_varlen).
Compare greedy continuations static vs paged for both.
"""
import os, sys, time
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
import torch as _t
import infinicore as ic
from infinilm.infer_engine import InferEngine, GenerationConfig
from infinilm.cache.cache import PagedKVCacheConfig, StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.modeling_utils import load_model_state_dict_by_file
from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained(MODEL_DIR)

# pick single-token prompts
for cand in ["Hello", " The", "1", "Q"]:
    ids = TOK(cand)["input_ids"]
    print(f"SINGLE-CHECK {cand!r} -> {ids}", flush=True)

PROMPTS = {
    "one_tok": TOK("Hello")["input_ids"],
    "multi_tok": TOK("1+1=")["input_ids"],
    "chat": TOK(TOK.apply_chat_template(
        [{"role": "user", "content": "What is 17+26? Answer with the number only."}],
        tokenize=False, add_generation_prompt=True))["input_ids"],
}
for k, v in PROMPTS.items():
    print(f"PROMPT {k}: {len(v)} tokens {v[:10]}", flush=True)


def build(mode):
    if mode == "static":
        cc = StaticKVCacheConfig(max_batch_size=1, max_cache_len=4096)
        e = InferEngine(model_path=MODEL_DIR, device=ic.device("mars", 0),
                        distributed_config=DistConfig(1), cache_config=cc,
                        enable_graph_compiling=False, attention_backend="default",
                        weight_load_mode="sync")
    else:
        cc = PagedKVCacheConfig(num_blocks=64, block_size=256, max_batch_size=1)
        e = InferEngine(model_path=MODEL_DIR, device=ic.device("mars", 0),
                        distributed_config=DistConfig(1), cache_config=cc,
                        enable_graph_compiling=False, attention_backend="flash-attn",
                        weight_load_mode="sync")
    load_model_state_dict_by_file(e, MODEL_DIR, dtype=e.dtype)
    ic.sync_device()
    return e


def gen(engine, ids, n):
    gc = GenerationConfig(max_new_tokens=n, temperature=1.0, top_k=1, top_p=1.0,
                          eos_token_id=[151645, 151643], stop_on_eos=True)
    out = engine.generate(input_ids=ic.from_list([list(ids)], dtype=ic.int64),
                          generation_config=gc)
    return [int(t.to_numpy()[0]) for t in out]


results = {}
for mode in ["static", "paged"]:
    t0 = time.perf_counter()
    e = build(mode)
    print(f"[{mode}] build {time.perf_counter()-t0:.0f}s", flush=True)
    for name, ids in PROMPTS.items():
        n = 12
        toks = gen(e, ids, n)
        results[(mode, name)] = toks
        print(f"[{mode}] {name} GEN: {toks}", flush=True)
        print(f"[{mode}] {name} TXT: {TOK.decode(toks)!r}", flush=True)
    del e

print("==== COMPARE ====")
for name in PROMPTS:
    s = results[("static", name)]
    p = results[("paged", name)]
    same = s == p
    div = next((i for i, (a, b) in enumerate(zip(s, p)) if a != b), None)
    print(f"{name}: same={same} first_div_idx={div} static={s[:8]} paged={p[:8]}", flush=True)
print("BP_DEBUG4_DONE")
