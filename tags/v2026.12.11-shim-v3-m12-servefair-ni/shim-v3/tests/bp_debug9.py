#!/usr/bin/env python
"""BP debug probe 9: decode-only BP driver — ingest prompt 1 token/step via
forward_raw so every step routes to mha_kvcache_ (proved bitwise-correct).

1) static engine reference (greedy) on chat prompt
2) decode-only paged engine on same prompt -> bitwise token comparison
3) 600-token-class prompt: correctness + timing (token-wise prefill ms/tok,
   decode ms/tok over 128 new tokens, e2e)
"""
import os, time
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
import numpy as np
import torch as _t
import infinicore as ic
from infinilm.infer_engine import InferEngine, GenerationConfig
from infinilm.cache.cache import PagedKVCacheConfig, StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.modeling_utils import load_model_state_dict_by_file
from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained(MODEL_DIR)
EOS = [151645, 151643]
BS = 256


def build(mode):
    if mode == "static":
        cc = StaticKVCacheConfig(max_batch_size=1, max_cache_len=4096)
        ab = "default"
    else:
        cc = PagedKVCacheConfig(num_blocks=64, block_size=BS, max_batch_size=1)
        ab = "flash-attn"
    e = InferEngine(model_path=MODEL_DIR, device=ic.device("mars", 0),
                    distributed_config=DistConfig(1), cache_config=cc,
                    enable_graph_compiling=False, attention_backend=ab,
                    weight_load_mode="sync")
    load_model_state_dict_by_file(e, MODEL_DIR, dtype=e.dtype)
    ic.sync_device()
    return e


def gen_static(e, ids, n):
    gc = GenerationConfig(max_new_tokens=n, temperature=1.0, top_k=1, top_p=1.0,
                          eos_token_id=EOS, stop_on_eos=True)
    out = e.generate(input_ids=ic.from_list([list(ids)], dtype=ic.int64),
                     generation_config=gc)
    return [int(t.to_numpy()[0]) for t in out]


import ctypes

def argmax_bf16(t):
    n = t.numel()
    buf = (ctypes.c_uint16 * n).from_address(t.data_ptr())
    raw = np.ctypeslib.as_array(buf).astype(np.uint32) << 16
    logits = raw.view(np.float32).astype(np.float64)
    return int(np.argmax(logits))


def gen_decode_only(e, ids, n):
    """Ingest prompt one token per step; every step uses decode metadata."""
    T = len(ids)
    max_blocks = (T + n + BS - 1) // BS
    bt = ic.from_list([list(range(max_blocks))], dtype=ic.int32)
    logits_out = None
    out_ids = []
    past = 0
    t_prefill0 = time.perf_counter()
    n_prefill_steps = 0
    t_decode0 = None
    n_decode_steps = 0
    for step in range(T + n):
        tok = ids[past] if past < T else next_tok
        input_ids = ic.from_list([[tok]], dtype=ic.int64)
        pos = ic.from_list([past], dtype=ic.int64)
        slot = ic.from_list([past], dtype=ic.int64)
        past_l = ic.from_list([past], dtype=ic.int32)
        total_l = ic.from_list([past + 1], dtype=ic.int32)
        cuseq = ic.from_list([0, 1], dtype=ic.int32)
        ioff = ic.from_list([0, 1], dtype=ic.int32)
        out = e.forward_raw(
            input_ids=input_ids, position_ids=pos, past_kv_lengths=past_l,
            total_kv_lengths=total_l, input_offsets=ioff, cu_seqlens=cuseq,
            block_tables=bt, slot_mapping=slot, temperature=1.0, top_k=1, top_p=1.0)
        next_tok = argmax_bf16(out["logits"])
        past += 1
        if step < T:
            n_prefill_steps += 1
        else:
            if t_decode0 is None:
                t_decode0 = time.perf_counter()
            n_decode_steps += 1
            if next_tok in EOS:
                break
            out_ids.append(next_tok)
    t_prefill = t_decode0 - t_prefill0 if t_decode0 else time.perf_counter() - t_prefill0
    t_decode = time.perf_counter() - t_decode0 if t_decode0 else 0.0
    stats = {
        "prefill_ms_per_tok": t_prefill / max(n_prefill_steps, 1) * 1000.0,
        "decode_ms_per_tok": t_decode / max(n_decode_steps, 1) * 1000.0,
        "e2e": (time.perf_counter() - t_prefill0),
        "n_prompt": T, "n_gen": len(out_ids),
    }
    return out_ids, stats


msg = TOK.apply_chat_template([{"role": "user", "content": "What is 17+26? Answer with the number only."}],
                              tokenize=False, add_generation_prompt=True)
chat_ids = TOK(msg)["input_ids"]
long_text = ("The quick brown fox jumps over the lazy dog. " * 40)
long_prompt = TOK(TOK.apply_chat_template(
    [{"role": "user", "content": long_text + " Now reply with the single word: done."}],
    tokenize=False, add_generation_prompt=True))["input_ids"]
print(f"chat prompt {len(chat_ids)} tok; long prompt {len(long_prompt)} tok", flush=True)

print("==== static reference ====", flush=True)
es = build("static")
ref_chat = gen_static(es, chat_ids, 24)
print("[static] chat GEN:", ref_chat[:24], flush=True)
print("[static] chat TXT:", repr(TOK.decode(ref_chat)), flush=True)
del es

print("==== paged decode-only ====", flush=True)
ep = build("paged")
got_chat, st_chat = gen_decode_only(ep, chat_ids, 24)
print("[decode-only] chat GEN:", got_chat, flush=True)
print("[decode-only] chat TXT:", repr(TOK.decode(got_chat)), flush=True)
print("[decode-only] chat STATS:", st_chat, flush=True)
match = ref_chat[:len(got_chat)] == got_chat
print(f"[decode-only] chat MATCH_STATIC={match}", flush=True)

got_long, st_long = gen_decode_only(ep, long_prompt, 128)
print("[decode-only] long TXT:", repr(TOK.decode(got_long))[:200], flush=True)
print("[decode-only] long STATS:", st_long, flush=True)
print("BP_DEBUG9_DONE")
