"""PROBE H — is the module-vs-functional GEMM difference real, deterministic,
dtype-related, or a stale-weight issue?"""
import json

import torch as _torch
import torch as real_torch

from transformers import AutoTokenizer
import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
import infinitorch.nn.functional as F
from infinitorch.services.foreign_stream import foreign_stream_attach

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
attn0 = model.model.layers[0].self_attn
w = attn0.q_proj.weight
HID = cfgd["hidden_size"]

print(f"[probeH] weight dtype={w.dtype} shape={tuple(w.shape)} type={type(attn0.q_proj).__name__}")

# BEFORE any model.forward
x1 = ln1 = model.model.layers[0].input_layernorm(model.model.embed_tokens(from_torch(pids)))
x5 = ln1.to_torch().view(-1, HID)
a1 = F.linear(from_torch(x5), w, None, weight_is_wT=True).to_torch()
a2 = F.linear(from_torch(x5), w, None, weight_is_wT=True).to_torch()
b1 = attn0.q_proj(from_torch(x5)).to_torch()
b2 = attn0.q_proj(from_torch(x5)).to_torch()
print(f"[probeH] before-forward: linear vs linear {float((a1-a2).abs().max()):.3e} | "
      f"module vs module {float((b1-b2).abs().max()):.3e} | linear vs module {float((a1.reshape(-1, 8192)-b1.reshape(-1, 8192)).abs().max()):.3e}")
print(f"[probeH] dtypes: linear={a1.dtype} module={b1.dtype}")

# AFTER a model.forward (state change check)
out = model.forward(input_ids=it.from_torch(pids), past_key_values=it.memory.StaticKVCache(
    8, cfg.num_key_value_heads, cfg.head_dim, 16, it.dtype.bfloat16, "mars:0"), use_cache=True)
a3 = F.linear(from_torch(x5), w, None, weight_is_wT=True).to_torch()
b3 = attn0.q_proj(from_torch(x5)).to_torch()
print(f"[probeH] after-forward: linear vs before {float((a3-a1).abs().max()):.3e} | "
      f"module vs before {float((b3-b1).abs().max()):.3e} | linear vs module {float((a3.reshape(-1,8192)-b3.reshape(-1,8192)).abs().max()):.3e}")

# functional.linear with the module's *weight object* vs a fresh from_torch handle
w2 = attn0.q_proj.weight
a4 = F.linear(x5, w2, None, weight_is_wT=True).to_torch()   # pass shim tensor directly
print(f"[probeH] linear(shim-x) vs linear(torch-x): {float((a4.reshape(-1,8192)-a1.reshape(-1,8192)).abs().max()):.3e}")
