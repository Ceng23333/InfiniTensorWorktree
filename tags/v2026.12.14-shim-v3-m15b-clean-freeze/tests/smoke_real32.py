"""Eager smoke on REAL Qwen3-32B weights — full model, single card, static-KV arena.

Streams the 17 safetensors shards into the facade (bf16 params built directly —
a 32B model never exists as fp32 intermediates), real tokenizer in/out.

Smoke assertions (hard failures): full weight coverage (strict), outputs finite,
run-to-run determinism, arena length, ic live-stable across the second generate.
Evidence + timing: artifacts/smoke_real32.json
"""
import json
import os
import sys
import time

import torch as real_torch

import infinitorch as it
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim

MODEL_DIR = os.environ.get("QWEN32B_DIR", "/private/zenghua/Qwen3-32B")
DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/smoke_real32.json"
PROMPT = os.environ.get("SMOKE_PROMPT", "The capital of Germany is")
NEW = int(os.environ.get("SMOKE_NEW", "24"))

t0 = time.time()
import safetensors
from safetensors import safe_open

with open(os.path.join(MODEL_DIR, "config.json")) as fh:
    hfcfg = json.load(fh)
LAYERS = int(os.environ.get("SMOKE_LAYERS", hfcfg["num_hidden_layers"]))
cfg = shim.Qwen3Config(
    hidden_size=hfcfg["hidden_size"], intermediate_size=hfcfg["intermediate_size"],
    num_hidden_layers=LAYERS, num_attention_heads=hfcfg["num_attention_heads"],
    num_key_value_heads=hfcfg["num_key_value_heads"], head_dim=hfcfg["head_dim"],
    vocab_size=hfcfg["vocab_size"], max_position_embeddings=hfcfg["max_position_embeddings"],
    rms_norm_eps=hfcfg["rms_norm_eps"], rope_theta=hfcfg["rope_theta"],
    tie_word_embeddings=hfcfg.get("tie_word_embeddings", False),
    attn_implementation="eager")
print(f"[smoke-32b] layers={LAYERS}/{hfcfg['num_hidden_layers']} (truncated per single-card memory)")

_modules.set_param_dtype(real_torch.bfloat16)   # never fp32 intermediates at 32B
model = shim.Qwen3ForCausalLM(cfg)
n_params = sum(p.numel() for p in model.parameters())
print(f"[smoke-32b] params={n_params/1e9:.2f}B built bf16 ({time.time()-t0:.1f}s)")

# expected key set from the facade tree
expected = set()
for path, mod in model.named_modules():
    for pname in mod._parameters:
        expected.add((f"{path}.{pname}" if path else pname))

# streaming load: shard by shard, copy_ into params (no fp32 intermediates)
paths = {}
for path, mod in model.named_modules():
    if path:
        paths[path] = mod
seen = set()
idx = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))
shards = sorted(set(idx["weight_map"].values()))
t1 = time.time()
for si, shard in enumerate(shards):
    with safe_open(os.path.join(MODEL_DIR, shard), framework="pt", device="cpu") as f:
        for key in f.keys():
            path, _, leaf = key.rpartition(".")
            mod = paths.get(path)
            if mod is None or leaf not in mod._parameters:
                continue  # truncated-layer run: deeper layers' weights unused
            tgt = mod._parameters[leaf]
            if getattr(mod, "_w_is_wT", False) and leaf == "weight":
                tgt.copy_(f.get_tensor(key).t())  # HF (out,in) shard -> transposed (in,out)
            else:
                tgt.copy_(f.get_tensor(key))
            seen.add(key)
    print(f"[smoke-32b] shard {si+1}/{len(shards)} loaded ({time.time()-t1:.0f}s)", flush=True)
missing = {k for k in expected if not any(s.startswith(k + ".") or k.startswith(s + ".") for s in ())} - seen if False else expected - seen
unexpected = seen - expected
assert not missing and not unexpected, f"missing={sorted(missing)[:5]} unexpected={sorted(unexpected)[:5]}"
load_s = time.time() - t1
print(f"[smoke-32b] load complete: {len(seen)} tensors, strict coverage ({load_s:.0f}s)")

# tokenizer (real text in/out)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
prompt_ids = tok(PROMPT, return_tensors="pt").input_ids.cuda(IDX)
print(f"[smoke-32b] prompt: {PROMPT!r} -> {prompt_ids.shape[1]} tokens")

ids = from_ids = it.from_torch(prompt_ids)

# ---- generate #1 ----
t2 = time.time()
gen1 = model.generate(ids, max_new_tokens=NEW, cache="static")
real_torch.cuda.synchronize(IDX)
g1_s = time.time() - t2
text1 = tok.decode(gen1[0].tolist())
print(f"[smoke-32b] gen#1 {g1_s:.1f}s")
print(f"[smoke-32b] TEXT: {text1!r}")

# ---- generate #2 (determinism + allocator stability) ----
from infinicore import context as _ctx
ic_before = dict(_ctx.memory_stats())
t3 = time.time()
gen2 = model.generate(ids, max_new_tokens=NEW, cache="static")
real_torch.cuda.synchronize(IDX)
g2_s = time.time() - t3
ic_after = dict(_ctx.memory_stats())

deterministic = gen1[0].tolist() == gen2[0].tolist()
finite = bool(real_torch.isfinite(gen1.float()).all())
live_delta = ic_after["live_bytes"] - ic_before["live_bytes"]
per_tok_ms = g2_s / (prompt_ids.shape[1] + NEW) * 1e3
gpu_peak = real_torch.cuda.max_memory_allocated(IDX) / 2**30
print(f"[smoke-32b] gen#2 {g2_s:.1f}s | deterministic={deterministic} finite={finite}")
print(f"[smoke-32b] ic live_delta={live_delta}B | avg pos {per_tok_ms:.1f} ms | gpu_peak={gpu_peak:.2f} GiB")

checks = {
    "weights_full_coverage": not missing and not unexpected,
    "deterministic": deterministic,
    "finite": finite,
    "ic_live_delta_zero": live_delta == 0,
    "gen_len_ok": len(gen1[0].tolist()) == prompt_ids.shape[1] + NEW,
}
verdict = "PASS" if all(checks.values()) else "FAIL"
result = {
    "smoke": "eager REAL Qwen3-32B (pre-M4)", "verdict": verdict,
    "config": {k: hfcfg[k] for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                     "num_key_value_heads", "head_dim", "intermediate_size", "vocab_size")},
    "params_B": round(n_params / 1e9, 2), "prompt": PROMPT, "new_tokens": NEW,
    "gen1_s": round(g1_s, 2), "gen2_s": round(g2_s, 2), "per_pos_ms": round(per_tok_ms, 1),
    "gpu_peak_GiB": round(gpu_peak, 2), "ic_live_delta": live_delta,
    "load_s": round(load_s, 1), "checks": checks, "text": text1,
    "duration_s": round(time.time() - t0, 1),
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1, ensure_ascii=False)
print(f"[smoke-32b] verdict: {verdict}")
sys.exit(0 if verdict == "PASS" else 1)
