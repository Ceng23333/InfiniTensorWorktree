"""G-M3-1 — static-vs-dynamic KV parity + KV oracle.

The KV-oracle port (closes F-1's missing KV-oracle): after the same token
sequence, the ic-owned arena contents must equal the dynamic (cat) cache
contents BITWISE per layer, and greedy generation must be identical.
Evidence: artifacts/g_m3_static_parity.json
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
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m3_static_parity.json"

ref = real_torch.load("refs/gate_b_tiny.pt", map_location="cpu", weights_only=True)
results = []
t0 = time.time()

for dt_name, cast in (("fp32", lambda m: m), ("bf16", lambda m: m.bfloat16())):
    real_torch.manual_seed(0)
    cfg = shim.Qwen3Config(**ref["tiny"], attn_implementation="eager")
    model = cast(shim.Qwen3ForCausalLM(cfg))
    model.load_state_dict(ref["sd"])
    ids = it.tensor(ref["ids"].tolist(), dtype=it.int64, device=DEV)

    # dynamic path (M2 baseline)
    toks_dyn = model.generate(ids, max_new_tokens=16, cache="dynamic")
    # static path (M3 arena)
    toks_stat = model.generate(ids, max_new_tokens=16, cache="static")

    match = toks_dyn[0].tolist() == toks_stat[0].tolist()
    ref_match = toks_stat[0].tolist() == ref["gen_bf16" if dt_name == "bf16" else "gen"][0].tolist()
    results.append({"dtype": dt_name, "dynamic": toks_dyn[0].tolist(), "static": toks_stat[0].tolist(),
                    "dyn_eq_static": match, "static_eq_hf": ref_match,
                    "pass": match and ref_match})
    print(f"[g-m3-1] {dt_name}: dyn==static {match} | static==HF {ref_match}")

    # KV oracle: same prompt prefill — arena contents vs dynamic cache, bitwise
    dyn_cache = shim.Qwen3Cache()
    model.forward(input_ids=ids, past_key_values=dyn_cache, use_cache=True)
    stat_cache = it.memory.StaticKVCache(cfg.num_hidden_layers, cfg.num_key_value_heads,
                                         cfg.head_dim, 64, it.dtype.bfloat16 if dt_name == "bf16" else it.dtype.float32,
                                         f"mars:{IDX}")
    model.forward(input_ids=ids, past_key_values=stat_cache, use_cache=True)
    T = int(ids.shape[1])
    for layer in range(cfg.num_hidden_layers):
        k_dyn = dyn_cache._k[layer]
        v_dyn = dyn_cache._v[layer]
        k_stat = stat_cache.k_view(layer, T)
        v_stat = stat_cache.v_view(layer, T)
        ek = real_torch.equal(k_dyn.to_torch(), k_stat.to_torch())
        ev = real_torch.equal(v_dyn.to_torch(), v_stat.to_torch())
        results.append({"dtype": dt_name, "layer": layer, "kv_bitwise_equal": bool(ek and ev),
                        "pass": bool(ek and ev)})
        print(f"[g-m3-1] {dt_name} layer{layer}: K bitwise {ek} | V bitwise {ev}")

failed = [r for r in results if not r["pass"]]
verdict = "PASS" if not failed else "FAIL"
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump({"gate": "G-M3-1", "verdict": verdict, "duration_s": round(time.time() - t0, 2),
               "results": results}, fh, indent=1)
print(f"[g-m3-1] verdict: {verdict}")
sys.exit(0 if verdict == "PASS" else 1)
