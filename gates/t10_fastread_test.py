#!/usr/bin/env python3
"""CPU dry-run of the fast shard reader: tensors must equal safetensors' own get_tensor() for every key (bitwise)."""
import sys, time
sys.path.insert(0, "/root/zenghua/qwen3-transfer/worktree/InfiniLM/python")
import torch
from safetensors import safe_open
from infinilm.modeling_utils import _read_safetensors_shard
path = sys.argv[1]
t0 = time.perf_counter(); sd, buf = _read_safetensors_shard(path, torch.bfloat16, (".e_score_correction_bias", ".weight_scale")); t1 = time.perf_counter()
bad = 0; n = 0; kinds = {}
with safe_open(path, framework="pt") as f:
    for k in f.keys():
        a = f.get_tensor(k); b = sd[k]; n += 1
        kinds[str(a.dtype)] = kinds.get(str(a.dtype), 0) + 1
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            bad += 1
print(f"{path.split('/')[-1]}: {n} tensors, mismatches={bad}, dtypes={kinds}, read+views {t1-t0:.2f}s, buf alive={sys.getrefcount(buf) > 2}")
