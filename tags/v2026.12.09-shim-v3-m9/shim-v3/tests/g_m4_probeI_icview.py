"""PROBE I — single-token ln in an IC-OWNED buffer; compare:
  (1) raw C.matmul_ ic/ic                      (decoder segment math)
  (2) module q_proj called on the IC buffer    (from_torch view of ic memory)
  (3) module q_proj called on a torch COPY     (safe route)
If (2) differs from (1)/(3), from_torch views over ic-owned memory are broken
(packing/stride bug) — and THAT is what corrupts any shim-module computation
that touches decoder buffers, including differential harnesses.
"""
import json

import torch as _torch
import torch as real_torch

from transformers import AutoTokenizer
import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
import infinitorch.nn.functional as F
from infinitorch.tensor import empty as ic_empty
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
attn0 = model.model.layers[0].self_attn
H, HD = cfg.num_attention_heads, cfg.head_dim
HID = cfgd["hidden_size"]

for M in (1, 5):
    # ic-owned ln buffer with real values
    ln_ic = ic_empty(M, HID, dtype=it.dtype.bfloat16, device="mars:0")
    emb = model.model.embed_tokens(from_torch(pids)).to_torch().view(-1, HID)[:M].contiguous()
    _C.rms_norm_(ln_ic._u, from_torch(emb)._u,
                 from_torch(model.model.layers[0].input_layernorm.weight)._u, cfg.rms_norm_eps)
    ln_ic_t = ln_ic.to_torch()
    ln_ic_tt = ln_ic_t.view(M, HID).contiguous()          # torch-owned copy of same values

    # (1) raw C.matmul_ ic/ic
    q1 = ic_empty(M, H * HD, dtype=it.dtype.bfloat16, device="mars:0")
    _C.matmul_(q1._u, ln_ic._u, from_torch(attn0.q_proj.weight)._u, 1.0)

    # (2) module on the IC buffer (shim tensor wrapping ic memory)
    q2 = attn0.q_proj(ln_ic).to_torch()

    # (3) module on torch copy
    q3 = attn0.q_proj(from_torch(ln_ic_tt)).to_torch()

    # (4) functional.linear on torch copy
    q4 = F.linear(from_torch(ln_ic_tt), attn0.q_proj.weight, None, weight_is_wT=True).to_torch()

    print(f"[probeI] M={M}: raw-ic/ic vs torch-copy-module  "
          f"{float((q1.to_torch().view(M,-1).float()-q3.view(M,-1).float()).abs().max()):.4e}")
    print(f"[probeI] M={M}: module(ic-view) vs module(torch) "
          f"{float((q2.view(M,-1).float()-q3.view(M,-1).float()).abs().max()):.4e}")
    print(f"[probeI] M={M}: module(torch) vs functional     "
          f"{float((q3.view(M,-1).float()-q4.view(M,-1).float()).abs().max()):.4e}")
    print(f"[probeI] M={M}: norms raw={float(q1.to_torch().float().norm()):.3f} "
          f"mod-ic={float(q2.float().norm()):.3f} mod-torch={float(q3.float().norm()):.3f}")
