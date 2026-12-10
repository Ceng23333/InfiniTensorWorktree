"""Gate B (shim, v2): per-submodule differential trace HF vs shim-on-Mars, then logits + greedy."""
import os
import sys
import time

import torch as real_torch

import infinitorch as torch
from infinitorch import oracle
from infinitorch.nn.modules import Module
import infinitorch.hf.models.qwen3 as shim  # noqa: E402

print(f"[gate-b] infinitorch {torch.__version__} | GEMM backend={os.environ.get('INFINILM_MARS_GEMM_BACKEND')} | dev={torch.cuda.get_device_name(0)}")
ref_path, attn_impl, dtype_name = sys.argv[1], sys.argv[2], sys.argv[3]
ref = real_torch.load(ref_path, map_location="cpu", weights_only=True)
torch.cuda.set_device(0)
torch.selftest("cuda:0")
torch.reset_coverage()
cap_key = "capbf" if dtype_name == "bf16" else "cap32"

cfg = shim.Qwen3Config(**ref["tiny"], attn_implementation=attn_impl)
model = shim.Qwen3ForCausalLM(cfg)
if dtype_name == "bf16":
    model.bfloat16()
model.load_state_dict(ref["sd"])
print(f"[gate-b] built+loaded dtype={next(model.parameters()).dtype} attn={attn_impl}")

# per-submodule capture via Module.__call__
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

print("[gate-b] per-module diff vs HF (%s):" % dtype_name)
worst = ("", 0.0)
for name in ref["watch"] + ["logits"]:
    if name in store and name in ref[cap_key]:
        g, r = oracle.np32(store[name]), oracle.np32(ref[cap_key][name])
        d = float(abs(g - r).max())
        denom = max(float(abs(r).max()), 1e-6)
        rel = d / denom
        flag = "  <-- " if rel > 0.05 else ""
        print(f"   {name:48s} max|d|={d:.3e} ref-max={denom:.3e} rel={rel:.3e} argmax-eq={float((g.argmax(-1) == r.argmax(-1)).mean()) if g.ndim >= 2 else -1:.3f}{flag}")
        if rel > worst[1]:
            worst = (name, rel)
print(f"[gate-b] worst module: {worst[0]} rel={worst[1]:.3e}")
print(oracle.diff(f"logits [{attn_impl}/{dtype_name}] vs HF", out.logits, ref[cap_key]["logits"]))
print(f"[gate-b] prefill(7 tokens) {t1*1e3:.1f} ms")

t0 = time.time()
gen = model.generate(ids, max_new_tokens=16)
torch.cuda.synchronize()
t2 = time.time() - t0
gen_ids = gen[0].tolist()
ref_gen = ref["gen_bf16" if dtype_name == "bf16" else "gen"][0].tolist()
print(f"[gate-b] shim greedy : {gen_ids}")
print(f"[gate-b] HF   greedy : {ref_gen}")
print(f"[gate-b] greedy MATCH={gen_ids == ref_gen}  16 tokens in {t2:.2f}s ({t2/16*1e3:.0f} ms/token)")
print("[gate-b] op coverage:\n" + torch.coverage_report())
