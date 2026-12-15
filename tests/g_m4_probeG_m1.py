"""PROBE G — M=1 (decode-shape) GEMM correctness: module linear vs shim matmul
vs raw C.matmul_, single token (1, 5120) @ (5120, 8192)."""
import json
import os

import torch as _torch
import torch as real_torch

from transformers import AutoTokenizer
import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
import infinitorch.nn.functional as F
from infinitorch.tensor import matmul as shim_matmul, empty as ic_empty
from infinitorch.services.foreign_stream import foreign_stream_attach
from infinicore.lib import _infinicore as _C

_modules.set_param_dtype(real_torch.bfloat16)
cfgd = json.load(open("/private/zenghua/Qwen3-32B/config.json"))
cfg = shim.Qwen3Config(hidden_size=cfgd["hidden_size"], intermediate_size=cfgd["intermediate_size"],
                       num_hidden_layers=8, num_attention_heads=cfgd["num_attention_heads"],
                       num_key_value_heads=cfgd["num_key_value_heads"], head_dim=cfgd["head_dim"],
                       vocab_size=cfgd["vocab_size"], max_position_embeddings=cfgd["max_position_embeddings"],
                       rms_norm_eps=cfgd["rms_norm_eps"], rope_theta=cfgd["rope_theta"],
                       tie_word_embeddings=False, attn_implementation="eager")
model = shim.Qwen3ForCausalLM(cfg)
paths = {}
for path, mod in model.named_modules():
    if path:
        paths[path] = mod
from safetensors import safe_open
shards = sorted(set(json.load(open("/private/zenghua/Qwen3-32B/model.safetensors.index.json"))["weight_map"].values()))
for shard in shards:
    with safe_open(f"/private/zenghua/Qwen3-32B/{shard}", framework="pt", device="cpu") as f:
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
tok = AutoTokenizer.from_pretrained("/private/zenghua/Qwen3-32B")
pids = tok("The capital of France is", return_tensors="pt").input_ids.cuda(0)

ln5 = model.model.layers[0].input_layernorm(model.model.embed_tokens(from_torch(pids)))
attn0 = model.model.layers[0].self_attn
w = attn0.q_proj.weight
H, HD = cfg.num_attention_heads, cfg.head_dim
HID = cfgd["hidden_size"]

for M in (1, 2, 5):
    x5 = ln5.to_torch().view(-1, HID)[:M].contiguous()          # (M, 5120) torch-owned
    ref = F.linear(from_torch(x5), w, None, weight_is_wT=True).to_torch().view(M, -1)

    o_shim = _torch.empty(M, H * HD, dtype=_torch.bfloat16, device="cuda")
    shim_matmul(from_torch(x5), from_torch(w), out=from_torch(o_shim))
    d1 = float((o_shim.float() - ref.float()).abs().max())

    a_ic = ic_empty(M, HID, dtype=it.dtype.bfloat16, device="mars:0")
    a_ic.to_torch().copy_(x5)
    o_ic = ic_empty(M, H * HD, dtype=it.dtype.bfloat16, device="mars:0")
    _C.matmul_(o_ic._u, a_ic._u, from_torch(w)._u, 1.0)
    d2 = float((o_ic.to_torch().float() - ref.float()).abs().max())

    # module forward on the same M rows
    ref_mod = attn0.q_proj(from_torch(x5)).to_torch().view(M, -1)
    d3 = float((ref_mod.float() - ref.float()).abs().max())

    print(f"[probeG] M={M}: shim_matmul d={d1:.4e} | raw C ic/ic d={d2:.4e} | module-vs-ref d={d3:.4e}")
