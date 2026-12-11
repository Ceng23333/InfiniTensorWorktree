#!/usr/bin/env python
"""BP debug probe 9c: single forward_raw step, verbose, to locate segfault."""
import os, sys, time, ctypes
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
import numpy as np
import infinicore as ic
from infinilm.infer_engine import InferEngine
from infinilm.cache.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.modeling_utils import load_model_state_dict_by_file
from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained(MODEL_DIR)
BS = 256
ep = InferEngine(model_path=MODEL_DIR, device=ic.device("mars", 0),
                 distributed_config=DistConfig(1),
                 cache_config=PagedKVCacheConfig(num_blocks=64, block_size=BS, max_batch_size=1),
                 enable_graph_compiling=False, attention_backend="flash-attn",
                 weight_load_mode="sync")
load_model_state_dict_by_file(ep, MODEL_DIR, dtype=ep.dtype)
ic.sync_device()
print("build ok", flush=True)

ids = TOK("Hello")["input_ids"]
bt = ic.from_list([[0, 1]], dtype=ic.int32)
print("metadata built", flush=True)
out = ep.forward_raw(
    input_ids=ic.from_list([[ids[0]]], dtype=ic.int64),
    position_ids=ic.from_list([0], dtype=ic.int64),
    past_kv_lengths=ic.from_list([0], dtype=ic.int32),
    total_kv_lengths=ic.from_list([1], dtype=ic.int32),
    input_offsets=ic.from_list([0, 1], dtype=ic.int32),
    cu_seqlens=ic.from_list([0, 1], dtype=ic.int32),
    block_tables=bt,
    slot_mapping=ic.from_list([0], dtype=ic.int64),
    temperature=1.0, top_k=1, top_p=1.0)
print("forward ok", flush=True)
lg = out["logits"]
print("logits shape", lg.shape, "dtype", lg.dtype, flush=True)
lg = lg.to(ic.device("cpu"))
n = lg.numel()
buf = (ctypes.c_uint16 * n).from_address(lg.data_ptr())
raw = np.ctypeslib.as_array(buf).astype(np.uint32) << 16
logits = raw.view(np.float32).astype(np.float64)
print("argmax:", int(np.argmax(logits)), "top2:", np.sort(logits)[-2:], flush=True)
print("BP_DEBUG9C_DONE")
