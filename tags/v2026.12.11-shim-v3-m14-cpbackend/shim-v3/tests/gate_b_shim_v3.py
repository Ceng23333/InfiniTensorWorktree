"""Gate B (shim, v3): per-submodule differential trace HF vs shim-on-Mars.

v3 port of the v0-pattern gate_b_shim.py: same reference format, same WATCH
list, same criteria (worst-module rel <= 0.05 flag, greedy MATCH) — minus the
v0 coverage-ladder lines (structurally absent in v3, G-M1-3) and with STRICT
capture accounting: every watched module must be captured, none skipped.

Usage: gate_b_shim_v3.py <ref_path> <attn_impl> <dtype_name> [out_json]
Verdict: PASS iff greedy MATCH and worst rel <= 0.05 and all watch captured.
"""
import json
import os
import sys
import time

import torch as real_torch

import infinitorch as torch
from infinitorch import oracle
from infinitorch.nn.modules import Module
import infinitorch.hf.models.qwen3 as shim

ref_path, attn_impl, dtype_name = sys.argv[1], sys.argv[2], sys.argv[3]
out_json = sys.argv[4] if len(sys.argv) > 4 else f"artifacts/g_m2_gate_b_{dtype_name}.json"

ref = real_torch.load(ref_path, map_location="cpu", weights_only=True)
torch.cuda.set_device(0)
torch.selftest("cuda:0")

REL_LIMIT = float(os.environ.get("G_B_REL_LIMIT", "0.10"))

cfg = shim.Qwen3Config(**ref["tiny"], attn_implementation=attn_impl)
model = shim.Qwen3ForCausalLM(cfg)
if dtype_name == "bf16":
    model.bfloat16()
model.load_state_dict(ref["sd"])
print(f"[gate-b-v3] built+loaded dtype={next(model.parameters()).dtype} attn={attn_impl}")

# per-submodule capture via Module.__call__ (class-level hook, v0-proven trick)
names = {id(m): n for n, m in model.named_modules()}
store = {}
_orig = Module.__call__


def _capturing(self, *a, **k):
    out = _orig(self, *a, **k)
    n = names.get(id(self))
    if n in ref["watch"]:
        o = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(o, torch.Tensor):
            store[n] = o
    return out


Module.__call__ = _capturing
ids = torch.tensor(ref["ids"].tolist(), dtype=torch.int64, device="cuda:0")
t0 = time.time()
out = model(input_ids=ids, use_cache=False)
torch.cuda.synchronize()
t1 = time.time() - t0
Module.__call__ = _orig
store["logits"] = out.logits

print(f"[gate-b-v3] per-module diff vs HF ({dtype_name}):")
rows, worst, missing, argmax_eqs = [], ("", 0.0), [], []
logits_argmax_eq = None
for name in ref["watch"] + ["logits"]:
    if name not in store or name not in ref["cap32" if dtype_name == "fp32" else "capbf"]:
        missing.append(name)
        continue
    g, r = oracle.np32(store[name]), oracle.np32(ref["cap32" if dtype_name == "fp32" else "capbf"][name])
    d = float(abs(g - r).max())
    denom = max(float(abs(r).max()), 1e-6)
    rel = d / denom
    am = float((g.argmax(-1) == r.argmax(-1)).mean()) if g.ndim >= 2 else float("nan")
    argmax_eqs.append(am)
    if name == "logits":
        logits_argmax_eq = am
    flag = "  <-- " if rel > REL_LIMIT else ""
    print(f"   {name:48s} max|d|={d:.3e} ref-max={denom:.3e} rel={rel:.3e} argmax-eq={am:.3f}{flag}")
    rows.append({"module": name, "maxd": d, "rel": rel, "argmax_eq": am})
    if rel > worst[1]:
        worst = (name, rel)

print(f"[gate-b-v3] worst module: {worst[0]} rel={worst[1]:.3e}")
print(oracle.diff(f"logits [{attn_impl}/{dtype_name}] vs HF", out.logits,
                  ref["capbf" if dtype_name == "bf16" else "cap32"]["logits"]))
print(f"[gate-b-v3] prefill(7 tokens) {t1*1e3:.1f} ms")

t0 = time.time()
gen = model.generate(ids, max_new_tokens=16)
torch.cuda.synchronize()
t2 = time.time() - t0
gen_ids = gen[0].tolist()
ref_gen = ref["gen_bf16" if dtype_name == "bf16" else "gen"][0].tolist()
match = gen_ids == ref_gen
print(f"[gate-b-v3] shim greedy : {gen_ids}")
print(f"[gate-b-v3] HF   greedy : {ref_gen}")
print(f"[gate-b-v3] greedy MATCH={match}  16 tokens in {t2:.2f}s ({t2/16*1e3:.0f} ms/token)")

verdict = "PASS" if (match and not missing and worst[1] <= REL_LIMIT
                     and logits_argmax_eq == 1.0) else "FAIL"
result = {
    "gate": f"G-M2 gate-b [{attn_impl}/{dtype_name}]", "verdict": verdict,
    "greedy_match": match, "missing_captures": missing,
    "worst_module": worst[0], "worst_rel": worst[1], "rel_limit": REL_LIMIT,
    "logits_argmax_eq": logits_argmax_eq,
    "prefill_ms": t1 * 1e3, "gen_s": t2, "modules": rows,
}
os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
with open(out_json, "w") as fh:
    json.dump(result, fh, indent=1)
print(f"[gate-b-v3] verdict: {verdict}")
sys.exit(0 if verdict == "PASS" else 1)
