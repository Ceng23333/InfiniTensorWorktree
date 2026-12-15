"""G-M3-2 — allocation-free decode (the allocator-decoupling proof) + census port.

Scopes (honest to the architecture stages):
  (a) arena construction: exactly 2*num_layers ic allocations, zero frees, live
      bytes == the arena bytes;
  (b) KV append path (the decoupling target): census over num_layers x N
      update() calls — ic alloc_count == free_count == 0 (data moves through
      registered regions, ic never allocates);
  (c) full decode steps: live_bytes returns to baseline every step (ic scratch
      outs are transient); per-step scratch alloc_count recorded as evidence
      (M4 graph capture pre-allocates those buffers);
  (d) dynamic-cache contrast recorded (per-step KV growth on the torch side).
Evidence: artifacts/g_m3_alloc_free.json
"""
import json
import os
import sys
import time

import torch as real_torch

import infinitorch as it
from infinitorch import from_torch
import infinitorch.hf.models.qwen3 as shim

DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
N_STEPS = int(os.environ.get("G_M3_STEPS", "20"))
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m3_alloc_free.json"

ref = real_torch.load("refs/gate_b_tiny.pt", map_location="cpu", weights_only=True)
cfg = shim.Qwen3Config(**ref["tiny"], attn_implementation="eager")
model = shim.Qwen3ForCausalLM(cfg).bfloat16()
model.load_state_dict(ref["sd"])
ids = it.tensor(ref["ids"].tolist(), dtype=it.int64, device=DEV)

checks = []
L = cfg.num_hidden_layers
KVH, HD = cfg.num_key_value_heads, cfg.head_dim
ARENA_BYTES = 2 * L * KVH * 64 * HD * 2  # 2 tensors/layer, (1,KVH,64,HD) bf16

# (a) arena construction census
with it.memory.census("arena_construction") as c_a:
    cache = it.memory.StaticKVCache(L, KVH, HD, 64, it.dtype.bfloat16, f"mars:{IDX}")
ok_a = (c_a["ic"]["alloc_count"] == 2 * L and c_a["ic"]["free_count"] == 0
        and c_a["ic"]["live_bytes"] == ARENA_BYTES)
checks.append({"check": "arena construction: 2L allocs, 0 frees, exact bytes",
               "pass": ok_a, "census": c_a})
print(f"[g-m3-2] (a) arena construction: {c_a['ic']}  pass={ok_a}")

# (b) KV append path: zero ic allocations
k_new = from_torch(real_torch.randn(1, KVH, 1, HD, device=DEV, dtype=real_torch.bfloat16))
v_new = from_torch(real_torch.randn(1, KVH, 1, HD, device=DEV, dtype=real_torch.bfloat16))
with it.memory.census("kv_append") as c_b:
    for step in range(N_STEPS):
        for layer in range(L):
            cache.update(layer, k_new, v_new)
ok_b = c_b["ic"]["alloc_count"] == 0 and c_b["ic"]["free_count"] == 0
checks.append({"check": f"KV append x{L}x{N_STEPS}: ic alloc_count == 0",
               "pass": ok_b, "census": c_b})
print(f"[g-m3-2] (b) append census: {c_b['ic']}  pass={ok_b}")

# (c) full decode steps: live_bytes back to baseline each step; scratch recorded
cache_c = it.memory.StaticKVCache(L, KVH, HD, 64, it.dtype.bfloat16, f"mars:{IDX}")
model.forward(input_ids=ids, past_key_values=cache_c, use_cache=True)  # warm prefill
scratch_per_step = None
ok_c = True
live_deltas = []
for step in range(N_STEPS):
    nxt = from_torch(real_torch.randint(0, cfg.vocab_size, (1, 1), device=DEV))
    with it.memory.census(f"decode_step_{step}") as c_s:
        model.forward(input_ids=nxt, past_key_values=cache_c, use_cache=True)
    real_torch.cuda.synchronize(IDX)
    if c_s["ic"]["live_bytes"] != 0:
        ok_c = False
    live_deltas.append(c_s["ic"]["live_bytes"])
    scratch_per_step = c_s["ic"]["alloc_count"] if scratch_per_step is None else scratch_per_step
    if c_s["ic"]["alloc_count"] != scratch_per_step:
        ok_c = False  # scratch must be constant per step
checks.append({"check": f"decode x{N_STEPS}: live_bytes delta 0, constant scratch",
               "pass": ok_c, "scratch_allocs_per_step": scratch_per_step,
               "live_bytes_deltas": live_deltas[:5]})
print(f"[g-m3-2] (c) decode: scratch/step={scratch_per_step}, live stable={ok_c}")
cache_c.release()

# (d) dynamic contrast (evidence, not a gate)
dyn = shim.Qwen3Cache()
model.forward(input_ids=ids, past_key_values=dyn, use_cache=True)
with it.memory.census("dynamic_decode") as c_d:
    for step in range(N_STEPS):
        nxt = from_torch(real_torch.randint(0, cfg.vocab_size, (1, 1), device=DEV))
        model.forward(input_ids=nxt, past_key_values=dyn, use_cache=True)
checks.append({"check": "dynamic contrast (torch-side per-step growth)", "pass": True,
               "census": c_d})
print(f"[g-m3-2] (d) dynamic contrast: {c_d['registry']}")

cache.release()
failed = [c for c in checks if not c["pass"]]
verdict = "PASS" if not failed else "FAIL"
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump({"gate": "G-M3-2", "verdict": verdict, "checks": checks}, fh, indent=1)
print(f"[g-m3-2] verdict: {verdict}")
sys.exit(0 if verdict == "PASS" else 1)
