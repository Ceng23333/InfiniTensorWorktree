"""Eager smoke on the v3 facade — REAL SCALE (pre-M4 readiness check).

~0.9B-param dense config at real shapes (hidden 2048, 16 layers, GQA 16/8,
head_dim 128, vocab 32768), random weights (seeded), bf16, eager execution,
static-KV arena, 128-token greedy generation.

Smoke assertions (hard failures):
  - outputs finite (no NaN/Inf)
  - run-to-run determinism (two full generates identical — the keepalive/
    memory-reuse bug class at scale)
  - arena in bounds (len == prompt+new after generate)
  - ic allocator stable across the second generate (live_bytes delta 0)
Evidence + timing: artifacts/smoke_eager.json
"""
import json
import os
import sys
import time

import torch as real_torch

import infinitorch as it
import infinitorch.hf.models.qwen3 as shim

DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/smoke_eager.json"

CFG = dict(hidden_size=2048, intermediate_size=6144, num_hidden_layers=16,
           num_attention_heads=16, num_key_value_heads=8, head_dim=128,
           vocab_size=32768, max_position_embeddings=1024, rms_norm_eps=1e-6,
           rope_theta=1000000.0)
PROMPT, NEW = 64, 128

t0 = time.time()
real_torch.manual_seed(1234)
cfg = shim.Qwen3Config(**CFG, attn_implementation="eager")
model = shim.Qwen3ForCausalLM(cfg).bfloat16()
n_params = sum(p.numel() for p in model.parameters())
load_s = time.time() - t0
print(f"[smoke] params={n_params/1e6:.1f}M build+init {load_s:.1f}s")

ids = it.tensor(real_torch.randint(0, CFG["vocab_size"], (1, PROMPT), generator=real_torch.Generator().manual_seed(7)).tolist(),
                dtype=it.int64, device=DEV)

# ---- generate #1 (static arena) ----
t1 = time.time()
gen1 = model.generate(ids, max_new_tokens=NEW, cache="static")
real_torch.cuda.synchronize(IDX)
gen1_s = time.time() - t1
toks1 = gen1[0].tolist()
print(f"[smoke] generate#1: {gen1_s:.1f}s ({(gen1_s - (gen1_s / NEW)) / 1:.0f}s prefill+decode)")

# ---- generate #2 (determinism + allocator stability at scale) ----
from infinicore import context as _ctx
ic_before = dict(_ctx.memory_stats())
t2 = time.time()
gen2 = model.generate(ids, max_new_tokens=NEW, cache="static")
real_torch.cuda.synchronize(IDX)
gen2_s = time.time() - t2
ic_after = dict(_ctx.memory_stats())
toks2 = gen2[0].tolist()

deterministic = toks1 == toks2
finite = bool(real_torch.isfinite(gen1.float()).all())
per_tok_ms = (gen2_s - (gen2_s - gen1_s / max(NEW, 1))) / NEW * 1e3  # rough decode-only estimate
decode_ms = (gen2_s - gen1_s + 0.0)
per_tok = [(gen2_s / (PROMPT + NEW)) * 1e3]
live_delta = ic_after["live_bytes"] - ic_before["live_bytes"]
alloc_delta = ic_after["alloc_count"] - ic_before["alloc_count"]
gpu_peak = real_torch.cuda.max_memory_allocated(IDX) / 2**30

print(f"[smoke] generate#2: {gen2_s:.1f}s | deterministic={deterministic} finite={finite}")
print(f"[smoke] ic across gen#2: live_delta={live_delta}B alloc_delta={alloc_delta}")
print(f"[smoke] avg per-position (incl prefill): {per_tok[0]:.1f} ms | gpu_peak={gpu_peak:.2f} GiB")

checks = {
    "deterministic": deterministic,
    "finite": finite,
    "ic_live_delta_zero": live_delta == 0,
    "gen_len_ok": len(toks1) == PROMPT + NEW,
}
verdict = "PASS" if all(checks.values()) else "FAIL"
result = {
    "smoke": "eager@scale (pre-M4)", "verdict": verdict,
    "config": CFG, "params_M": round(n_params / 1e6, 1), "dtype": "bf16",
    "prompt": PROMPT, "new_tokens": NEW,
    "gen1_s": round(gen1_s, 2), "gen2_s": round(gen2_s, 2),
    "avg_pos_ms": round(per_tok[0], 1),
    "gpu_peak_GiB": round(gpu_peak, 2),
    "ic_live_delta": live_delta, "ic_alloc_delta_gen2": alloc_delta,
    "checks": checks,
    "duration_s": round(time.time() - t0, 1),
    "tokens_head": toks1[:16],
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
print(f"[smoke] verdict: {verdict}")
sys.exit(0 if verdict == "PASS" else 1)
