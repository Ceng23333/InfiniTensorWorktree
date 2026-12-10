"""Probe: sequential requests in one process, arm-C eval pattern.

P1: capture-before-prefill + reset re-prefill (the failing server order).
P2: per-request decoder rebuild (gate-proven order: prefill -> capture -> steps).
"""
import contextlib
import json
import os
import sys
import time

import torch as real_torch

MODEL_DIR = "/private/zenghua/Qwen3-8B"
LAYERS = 36
IDX = 0
MAX_LEN = 2048

import infinitorch as it
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
from infinitorch import from_torch
from infinitorch.services.foreign_stream import foreign_stream_attach

_modules.set_param_dtype(real_torch.bfloat16)
cfgd = json.load(open(os.path.join(MODEL_DIR, "config.json")))
scfg = shim.Qwen3Config(hidden_size=cfgd["hidden_size"], intermediate_size=cfgd["intermediate_size"],
                        num_hidden_layers=LAYERS, num_attention_heads=cfgd["num_attention_heads"],
                        num_key_value_heads=cfgd["num_key_value_heads"], head_dim=cfgd["head_dim"],
                        vocab_size=cfgd["vocab_size"], max_position_embeddings=cfgd["max_position_embeddings"],
                        rms_norm_eps=cfgd["rms_norm_eps"], rope_theta=cfgd["rope_theta"],
                        tie_word_embeddings=False, attn_implementation="eager")
model = shim.Qwen3ForCausalLM(scfg)
paths = {}
for path, mod in model.named_modules():
    if path:
        paths[path] = mod
from safetensors import safe_open
idxp = os.path.join(MODEL_DIR, "model.safetensors.index.json")
shards = sorted(set(json.load(open(idxp))["weight_map"].values()))
for shard in shards:
    with safe_open(os.path.join(MODEL_DIR, shard), framework="pt", device="cpu") as f:
        for key in f.keys():
            path, _, leaf = key.rpartition(".")
            mod = paths.get(path)
            if mod is None or leaf not in mod._parameters:
                continue
            tgt = mod._parameters[leaf]
            if getattr(mod, "_w_is_wT", False) and leaf == "weight":
                tgt.copy_(f.get_tensor(key).t())
            else:
                tgt.copy_(f.get_tensor(key))
foreign_stream_attach()

from transformers import AutoTokenizer
TOK = AutoTokenizer.from_pretrained(MODEL_DIR)


def gen_cached(decoder, prompt, n):
    decoder.cache.reset()
    tok = TOK(prompt, return_tensors="pt").input_ids.cuda(IDX)
    T = int(tok.shape[1])
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        out = model.forward(input_ids=from_torch(tok), past_key_values=decoder.cache, use_cache=True)
    nxt = int(out.logits.to_torch()[:, -1, :].argmax(-1))
    txt = []
    for _ in range(n):
        lg = decoder.step(nxt)
        nxt = int(lg.to_torch().reshape(1, -1).argmax(-1))
        if nxt == TOK.eos_token_id:
            break
        txt.append(TOK.decode([nxt]))
    return "".join(txt)


def new_decoder():
    cache = it.memory.StaticKVCache(LAYERS, scfg.num_key_value_heads, scfg.head_dim,
                                    MAX_LEN, it.dtype.bfloat16, f"mars:{IDX}")
    d = shim.CapturedStaticDecoder(model, cache, device_index=IDX)
    d.capture()
    return d


mode = sys.argv[1] if len(sys.argv) > 1 else "p2"

if mode == "p1":
    d = new_decoder()
    # capture BEFORE any real prefill, then reset + re-prefill per request
    print("[p1] r1:", repr(gen_cached(d, "The capital of France is", 20))[:200])
    print("[p1] r2:", repr(gen_cached(d, "What is 2+3? Answer with just the number.", 20))[:200])
else:
    for i, p in enumerate(["The capital of France is", "What is 2+3? Answer with just the number.",
                           "The capital of France is"]):
        t0 = time.perf_counter()
        d = new_decoder()
        tc = time.perf_counter() - t0
        t0 = time.perf_counter()
        txt = gen_cached(d, p, 20)
        print(f"[p2] r{i+1} (build {tc:.1f}s):", repr(txt)[:200], flush=True)
        del d
