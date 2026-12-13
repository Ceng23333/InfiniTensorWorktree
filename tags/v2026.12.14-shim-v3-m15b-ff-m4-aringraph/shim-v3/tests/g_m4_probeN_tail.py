"""PROBE N — decoder tail on the CORRECT (replica) h:
compare raw C.matmul_ lm_head GEMM (N=151936) vs module lm_head on the same
norm_out; and verify decoder h == replica h == eager h at value level.
"""
import contextlib
import io
import json
import os
import sys

import torch as _torch
import torch as real_torch

import infinitorch.services.graph.coordinator as _co
from infinitorch.services.graph.coordinator import READY as _READY


def _cap_eager(self):
    self._fn()
    self.graph = None
    self.state = _READY
    return self


_co.TorchSegment.capture = _cap_eager
_co.TorchSegment.replay = lambda self: self._fn()
_co.IcSegment.capture = _cap_eager
_co.IcSegment.replay = lambda self: self._fn()

MODEL_DIR = os.environ.get("QWEN32B_DIR", "/private/zenghua/Qwen3-32B")
LAYERS = 8

from transformers import AutoTokenizer
import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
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
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
pids = tok("The capital of France is", return_tensors="pt").input_ids.cuda(0)
T = int(pids.shape[1])
H, KV, HD = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
HID = cfgd["hidden_size"]
EPS = cfg.rms_norm_eps

# capture eager h at the final norm input
eager_h = {}


def hook():
    orig = model.model.norm.forward

    def f(x):
        eager_h["h"] = (x[0] if isinstance(x, tuple) else x).to_torch().clone()
        return orig(x)
    model.model.norm.forward = f


hook()

cache = it.memory.StaticKVCache(LAYERS, KV, HD, T + 10, it.dtype.bfloat16, "mars:0")
with contextlib.redirect_stdout(io.StringIO()):
    out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
step_tok = int(out.logits.to_torch()[:, -1].argmax(-1))
t = cache.seq_length(0)
decoder = shim.CapturedStaticDecoder(model, cache, device_index=0)
lg = decoder.step(step_tok)
real_torch.cuda.synchronize(0)
tok_dec = int(lg.to_torch()[:, -1].argmax(-1))
h_dec = decoder.h.to_torch().clone()
print(f"[probeN] decoder token={tok_dec} h_norm={float(h_dec.float().norm()):.4f}")

# eager reference h (from a fresh identical prefill + step)
cache2 = it.memory.StaticKVCache(LAYERS, KV, HD, T + 10, it.dtype.bfloat16, "mars:0")
with contextlib.redirect_stdout(io.StringIO()):
    model.forward(input_ids=it.from_torch(pids), past_key_values=cache2, use_cache=True)
eager_h.clear()
out2 = model.forward(input_ids=it.from_torch(_torch.tensor([[step_tok]]).cuda(0)),
                     past_key_values=cache2, use_cache=True)
tok_eager = int(out2.logits.to_torch()[:, -1].argmax(-1))
h_e = eager_h["h"].view(-1, HID)
print(f"[probeN] eager token={tok_eager} h_norm={float(h_e.float().norm()):.4f}")
print(f"[probeN] h decoder vs eager: max|d|={float((h_dec.view(-1, HID).float()-h_e.float()).abs().max()):.4e}")

# tails on the DECODER h
n_ic = decoder.norm_out
_C.rms_norm_(n_ic._u, decoder.h._u, from_torch(model.model.norm.weight)._u, EPS)
n_t = n_ic.to_torch().clone()
log_raw = _torch.empty(1, cfgd["vocab_size"], dtype=_torch.bfloat16, device="cuda")
_C.matmul_(from_torch(log_raw)._u, n_ic._u, from_torch(model.lm_head.weight)._u, 1.0)
log_mod = model.lm_head(from_torch(n_t)).to_torch()
log_e = out2.logits.to_torch()[:, -1, :].float()
print(f"[probeN] tail on decoder h: raw argmax={int(log_raw[:, -1].argmax(-1)) if log_raw.dim()==3 else int(log_raw.argmax(-1))} "
      f"module argmax={int(log_mod.argmax(-1))}")
print(f"[probeN] raw vs module logits max|d|={float((log_raw.float()-log_mod.float()).abs().max()):.4e}")
print(f"[probeN] module(decoder-h) vs eager logits max|d|={float((log_mod.float()-log_e).abs().max()):.4e}")

# tails on the EAGER h
n2 = model.model.norm(from_torch(h_e))
log_mod2 = model.lm_head(n2).to_torch()
log_raw2 = _torch.empty(1, cfgd["vocab_size"], dtype=_torch.bfloat16, device="cuda")
n_ic2 = it.empty(1, HID, dtype=it.dtype.bfloat16, device="mars:0")
n_ic2.to_torch().copy_(n2.to_torch())
_C.matmul_(from_torch(log_raw2)._u, n_ic2._u, from_torch(model.lm_head.weight)._u, 1.0)
print(f"[probeN] tail on eager h: module argmax={int(log_mod2.argmax(-1))} raw argmax={int(log_raw2.argmax(-1))} "
      f"max|d|={float((log_mod2.float()-log_raw2.float()).abs().max()):.4e}")
