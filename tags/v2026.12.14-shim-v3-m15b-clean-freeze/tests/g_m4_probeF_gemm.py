"""PROBE F — does operand residency (ic-owned vs torch-owned foreign memory)
change the raw C.matmul_ result? Compares four GEMM routes on identical values:
  1. module functional.linear (torch-owned activations, torch-owned out)  <- reference
  2. shim matmul, torch-owned a + torch-owned out
  3. raw C.matmul_, ic-owned a + ic-owned out   (decoder segment style)
  4. shim matmul, ic-owned a, torch-owned out
"""
import json
import os

import torch as real_torch

MODEL_DIR = os.environ.get("QWEN32B_DIR", "/private/zenghua/Qwen3-32B")
IDX = 0
LAYERS = 8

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
cfgd = json.load(open(f"{MODEL_DIR}/config.json"))
cfg = shim.Qwen3Config(hidden_size=cfgd["hidden_size"], intermediate_size=cfgd["intermediate_size"],
                       num_hidden_layers=LAYERS, num_attention_heads=cfgd["num_attention_heads"],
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
shards = sorted(set(json.load(open(f"{MODEL_DIR}/model.safetensors.index.json"))["weight_map"].values()))
for shard in shards:
    with safe_open(f"{MODEL_DIR}/{shard}", framework="pt", device="cpu") as f:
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
import torch as _torch
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
pids = tok("The capital of France is", return_tensors="pt").input_ids.cuda(IDX)

out = model.forward(input_ids=it.from_torch(pids), past_key_values=it.memory.StaticKVCache(
    LAYERS, cfg.num_key_value_heads, cfg.head_dim, 16, it.dtype.bfloat16, "mars:0"), use_cache=True)
w = model.model.layers[0].self_attn.q_proj.weight          # torch param (in, out) bf16
ln_t = model.model.layers[0].input_layernorm(model.model.embed_tokens(from_torch(pids)))
H, HD = cfg.num_attention_heads, cfg.head_dim
ref = F.linear(ln_t, w, None, weight_is_wT=True).to_torch()
_rf = ref if isinstance(ref, _torch.Tensor) else ref.to_torch()
_rf = _rf.view(-1, H * HD)
print(f"[probeF] ref (module linear, torch-owned): shape={tuple(_rf.shape)} norm={float(_rf.float().norm()):.4f}")

# 2. shim matmul, torch-owned a + torch-owned out
o2 = _torch.empty(ref.shape, dtype=ref.dtype, device="cuda") if False else None
# torch views: ln_t is a shim Tensor; derive both forms
_ln_tt = ln_t.to_torch().view(-1, cfgd["hidden_size"])
_ln_ic = ln_t
import torch as _torch
o2 = _torch.empty(*_ln_tt.shape[:-1] + (H * HD,), dtype=_torch.bfloat16, device="cuda")
shim_matmul(_ln_ic.view(-1, cfgd["hidden_size"]), from_torch(w), out=from_torch(o2.view(-1, H * HD)))
print(f"[probeF] shim matmul torch/torch : max|d|={float((o2.float()-_rf.float()).abs().max()):.4e}")

# 3. raw C.matmul_, ic-owned a + ic-owned out (decoder style)
a_ic = ic_empty(_ln_tt.shape[0], cfgd["hidden_size"], dtype=it.dtype.bfloat16, device="mars:0")
a_ic.to_torch().copy_(_ln_tt.view(-1, cfgd["hidden_size"]))
o_ic = ic_empty(_ln_tt.shape[0], H * HD, dtype=it.dtype.bfloat16, device="mars:0")
_C.matmul_(o_ic._u, a_ic._u, from_torch(w)._u, 1.0)
print(f"[probeF] raw C.matmul_ ic/ic      : max|d|={float((o_ic.to_torch().float()-_rf.float()).abs().max()):.4e}")

# 4. shim matmul with ic-owned input, torch-owned out
o4 = _torch.empty(*_ln_tt.shape[:-1] + (H * HD,), dtype=_torch.bfloat16, device="cuda")
shim_matmul(a_ic.view(-1, cfgd["hidden_size"]), from_torch(w), out=from_torch(o4.view(-1, H * HD)))
print(f"[probeF] shim matmul ic-in/torch-out: max|d|={float((o4.float()-_rf.float()).abs().max()):.4e}")

# 5. raw C.matmul_ ic-owned in, torch-owned out
o5 = _torch.empty(_ln_tt.shape[0], H * HD, dtype=_torch.bfloat16, device="cuda")
_C.matmul_(from_torch(o5)._u, a_ic._u, from_torch(w)._u, 1.0)
print(f"[probeF] raw C.matmul_ ic-in/torch-out: max|d|={float((o5.float()-_rf.float()).abs().max()):.4e}")

# 6. raw C.matmul_ torch-owned in, ic-owned out
o6 = ic_empty(_ln_tt.shape[0], H * HD, dtype=it.dtype.bfloat16, device="mars:0")
_C.matmul_(o6._u, from_torch(ln_t)._u, from_torch(w)._u, 1.0)
print(f"[probeF] raw C.matmul_ torch-in/ic-out: max|d|={float((o6.to_torch().float()-_rf.float()).abs().max()):.4e}")
