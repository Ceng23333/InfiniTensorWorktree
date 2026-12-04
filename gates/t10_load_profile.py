#!/usr/bin/env python3
"""Loader profile, Python half only (no GPU): time the per-shard steps the loader runs before handing tensors to the engine.
Usage (from InfiniLM/python on PYTHONPATH): $PY t10_load_profile.py <shard> [--dtype bf16]"""
import sys, time, os, json
sys.path.insert(0, "/root/zenghua/qwen3-transfer/worktree/InfiniLM/python")
import torch
from safetensors import safe_open
import infinicore
from infinilm.modeling_utils import load_state_dict, str_to_torch_dtype
shard = sys.argv[1]
dt = {"t": time.perf_counter()}
def lap(k):
    now = time.perf_counter(); dt[k] = now - dt["t"]; dt["t"] = now
with safe_open(shard, framework="pt") as f:
    keys = list(f.keys()); lap("open+keys")
    tensors = {k: f.get_tensor(k) for k in keys}; lap("get_tensor(all)")
    n_expert = sum(1 for k in keys if ".mlp.experts." in k and k.endswith(".weight")); n_scale = sum(1 for k in keys if k.endswith(".weight_scale"))
    nbytes = sum(t.numel() * t.element_size() for t in tensors.values()); lap("stat")
sd = load_state_dict(shard, device="cpu", dtype=torch.bfloat16, preserve_fp32_suffixes=(".e_score_correction_bias", ".weight_scale")); lap("loader.load_state_dict(1 shard)")
out = {}
for k, t in sd.items():
    out[k] = infinicore.from_torch(t)
lap("infinicore.from_torch(all)")
# second pass: from_torch again to see allocator effects
out2 = {k: infinicore.from_torch(t) for k, t in sd.items()}; lap("from_torch(2nd pass)")
print(json.dumps({"shard": os.path.basename(shard), "tensors": len(keys), "expert_weights": n_expert, "scales": n_scale, "GiB": round(nbytes / 2**30, 2),
                  "ms": {k: round(v * 1000) for k, v in dt.items() if k != "t"}}, indent=1))
