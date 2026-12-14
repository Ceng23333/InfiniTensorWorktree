#!/usr/bin/env python
"""BP debug probe 9b: paged engine only — decode-only driver (no static rebuild).
Static reference (same process previously): chat GEN ids recorded in bp_debug9.log.
"""
import os, time, ctypes
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
import numpy as np
import infinicore as ic
from infinilm.infer_engine import InferEngine, GenerationConfig
from infinilm.cache.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.modeling_utils import load_model_state_dict_by_file
from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained(MODEL_DIR)
EOS = [151645, 151643]
BS = 256

t0 = time.perf_counter()
ep = InferEngine(model_path=MODEL_DIR, device=ic.device("mars", 0),
                 distributed_config=DistConfig(1),
                 cache_config=PagedKVCacheConfig(num_blocks=64, block_size=BS, max_batch_size=1),
                 enable_graph_compiling=False, attention_backend="flash-attn",
                 weight_load_mode="sync")
load_model_state_dict_by_file(ep, MODEL_DIR, dtype=ep.dtype)
ic.sync_device()
print(f"paged build {time.perf_counter()-t0:.0f}s", flush=True)


def argmax_bf16(t):
    t = t.to(ic.device("cpu"))
    n = t.numel()
    buf = (ctypes.c_uint16 * n).from_address(t.data_ptr())
    raw = np.ctypeslib.as_array(buf).astype(np.uint32) << 16
    logits = raw.view(np.float32).astype(np.float64)
    return int(np.argmax(logits))


def gen_decode_only(e, ids, n):
    T = len(ids)
    max_blocks = (T + n + BS - 1) // BS
    bt = ic.from_list([list(range(max_blocks))], dtype=ic.int32)

    def step(tok, pos):
        out = e.forward_raw(
            input_ids=ic.from_list([[tok]], dtype=ic.int64),
            position_ids=ic.from_list([pos], dtype=ic.int64),
            past_kv_lengths=ic.from_list([pos], dtype=ic.int32),
            total_kv_lengths=ic.from_list([pos + 1], dtype=ic.int32),
            input_offsets=ic.from_list([0, 1], dtype=ic.int32),
            cu_seqlens=ic.from_list([0, 1], dtype=ic.int32),
            block_tables=bt,
            slot_mapping=ic.from_list([pos], dtype=ic.int64),
            temperature=1.0, top_k=1, top_p=1.0)
        return argmax_bf16(out["logits"])

    t0 = time.perf_counter()
    # token-wise prompt ingestion ("prefill" — decode-class steps, pathological)
    for i in range(T):
        nxt = step(ids[i], i)
    t_prefill = time.perf_counter() - t0
    t_decode0 = time.perf_counter()
    out_ids = [nxt]
    n_decode_steps = 1
    for j in range(n - 1):
        if nxt in EOS:
            break
        nxt = step(nxt, T + len(out_ids) - 1)
        out_ids.append(nxt)
        n_decode_steps += 1
    t_decode = time.perf_counter() - t_decode0
    stats = {"prefill_ms_per_tok": t_prefill / T * 1000.0,
             "decode_ms_per_tok": t_decode / max(n_decode_steps, 1) * 1000.0,
             "e2e": time.perf_counter() - t0, "n_prompt": T, "n_gen": len(out_ids)}
    return out_ids, stats


msg = TOK.apply_chat_template([{"role": "user", "content": "What is 17+26? Answer with the number only."}],
                              tokenize=False, add_generation_prompt=True)
chat_ids = TOK(msg)["input_ids"]
long_text = "The quick brown fox jumps over the lazy dog. " * 40
long_prompt = TOK(TOK.apply_chat_template(
    [{"role": "user", "content": long_text + " Now reply with the single word: done."}],
    tokenize=False, add_generation_prompt=True))["input_ids"]
print(f"chat {len(chat_ids)} tok, long {len(long_prompt)} tok", flush=True)

REF_CHAT = [151667, 198, 32313, 11, 1077, 594, 1490, 13, 576, 1196, 374, 10161,
            1128, 220, 16, 22, 5519, 220, 17, 21, 374, 13, 2379, 1366]

got_chat, st_chat = gen_decode_only(ep, chat_ids, 24)
print("[decode-only] chat GEN:", got_chat, flush=True)
print("[decode-only] chat TXT:", repr(TOK.decode(got_chat)), flush=True)
print("[decode-only] chat STATS:", st_chat, flush=True)
print(f"[decode-only] chat MATCH_STATIC={REF_CHAT[:len(got_chat)] == got_chat}", flush=True)

got_long, st_long = gen_decode_only(ep, long_prompt, 128)
print("[decode-only] long TXT:", repr(TOK.decode(got_long))[:200], flush=True)
print("[decode-only] long STATS:", st_long, flush=True)
print("BP_DEBUG9B_DONE")
