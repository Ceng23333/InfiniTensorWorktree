"""PROBE D — per-layer divergence localization for G-M4-3 parity break.

Two identical fresh caches, identical prefill (deterministic), then step 1 two ways:
  (A) eager model.forward (reference) with recorders hooked on every layer's
      input_layernorm / self_attn / post_attention_layernorm / mlp outputs
  (B) CapturedStaticDecoder.step (all segments eager via coordinator patch)
      with IT_DBG2-style prints
Prints per-layer norm pairs; the first diverging layer/stage localizes the bug.
"""
import json
import os
import sys
import time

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
DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
LAYERS = int(os.environ.get("SMOKE_LAYERS", "8"))

from transformers import AutoTokenizer
import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
from infinitorch.services.foreign_stream import foreign_stream_attach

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
pids = tok("The capital of France is", return_tensors="pt").input_ids.cuda(IDX)
T = int(pids.shape[1])
STEP_TOK = None

# --- recorders on shim modules (norms of outputs, per layer) ---
rec = {}


def _norm(x):
    try:
        t = x.to_torch() if hasattr(x, "to_torch") else x
        return float(t.float().norm())
    except Exception:
        return float("nan")


def hook_modules():
    for li, layer in enumerate(model.model.layers):
        def wrap(mod, key):
            orig = mod.forward
            def f(*a, _o=orig, _k=key, **kw):
                out = _o(*a, **kw)
                rec[_k] = _norm(out if not isinstance(out, tuple) else out[0])
                return out
            mod.forward = f
        wrap(layer.input_layernorm, f"{li}.ln1")
        wrap(layer.self_attn, f"{li}.attn")
        wrap(layer.post_attention_layernorm, f"{li}.ln2")
        wrap(layer.mlp, f"{li}.mlp")
    wrap0 = model.model.norm.forward
    model.model.norm.forward = lambda *a, _o=wrap0, **kw: _o(*a, **kw)


hook_modules()

import contextlib, io
def prefill_into(cache):
    with contextlib.redirect_stdout(io.StringIO()):
        out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
    return int(out.logits.to_torch()[:, -1, :].argmax(-1))

print(f"[probeD] loaded {LAYERS}L | prompt {T} tok")
nxt = prefill_into(it.memory.StaticKVCache(LAYERS, cfg.num_key_value_heads, cfg.head_dim,
                                           T + 10, it.dtype.bfloat16, f"mars:{IDX}"))
STEP_TOK = int(nxt)
print(f"[probeD] prefill next token: {STEP_TOK}")

# (A) eager reference step with recorders
cache_a = it.memory.StaticKVCache(LAYERS, cfg.num_key_value_heads, cfg.head_dim,
                                  T + 10, it.dtype.bfloat16, f"mars:{IDX}")
prefill_into(cache_a)
rec.clear()
out = model.forward(input_ids=it.from_torch(real_torch.tensor([[STEP_TOK]]).cuda(IDX)),
                    past_key_values=cache_a, use_cache=True)
tok_eager = int(out.logits.to_torch()[:, -1].argmax(-1))
eager_rec = dict(rec)
cache_a.release()
print(f"[probeD] eager step1 token: {tok_eager}")

# (B) decoder step (all-eager segments)
cache_b = it.memory.StaticKVCache(LAYERS, cfg.num_key_value_heads, cfg.head_dim,
                                  T + 10, it.dtype.bfloat16, f"mars:{IDX}")
decoder = shim.CapturedStaticDecoder(model, cache_b, device_index=IDX)
prefill_into(cache_b)
os.environ["IT_DBG2"] = "1"
import infinitorch
from infinicore import context as _ctx
_dbg_sync = _ctx.sync_stream

lg = decoder.step(STEP_TOK)
real_torch.cuda.synchronize(IDX)
tok_dec = int(lg.to_torch()[:, -1].argmax(-1))
print(f"[probeD] decoder step1 token: {tok_dec}")

# decoder-side per-layer numbers come from dbg2 prints; parse them from a rerun log
# here instead: directly recompute per-layer norms by re-running step() with prints.
print("\n[probeD] per-layer comparison (norm):")
print(f"{'L':>3} {'ln1(eag)':>10} {'attn(eag)':>10} {'ln2(eag)':>10} {'mlp(eag)':>10}")
for li in range(LAYERS):
    print(f"{li:>3} {eager_rec.get(f'{li}.ln1', float('nan')):10.4f} "
          f"{eager_rec.get(f'{li}.attn', float('nan')):10.4f} "
          f"{eager_rec.get(f'{li}.ln2', float('nan')):10.4f} "
          f"{eager_rec.get(f'{li}.mlp', float('nan')):10.4f}")
print("[probeD] decoder dbg2 lines are in the stderr/log; compare attn/mlp columns with [dbg2] o_out/mlp_out norms.")
