"""PROBE — G-M4-3 variant with torch attention segments forced EAGER.

Attribute the parity break: if parity restores with eager attention while the
ic segments stay captured, the corruption lives in the hcPytorch-captured
torch segments (capture-semantics bug, NOT capture rejection).
Everything else identical to g_m4_replay_decode.py.
"""
import json
import os
import statistics
import sys
import time

import torch as real_torch

# --- probe patch: TorchSegment runs fn eagerly, never captures ---
import infinitorch.services.graph.coordinator as _co
from infinitorch.services.graph.coordinator import READY as _READY


def _cap_eager(self):
    self._fn()
    self.graph = None
    self.state = _READY
    self.capture_error = None
    return self


_co.TorchSegment.capture = _cap_eager
_co.TorchSegment.replay = lambda self: self._fn()
# PROBE-C: make the ic segments eager too (no capture anywhere)
_co.IcSegment.capture = _cap_eager
_co.IcSegment.replay = lambda self: self._fn()

MODEL_DIR = os.environ.get("QWEN32B_DIR", "/private/zenghua/Qwen3-32B")
DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m4_probe_eagerattn.json"
LAYERS = int(os.environ.get("SMOKE_LAYERS", "8"))
NEW = int(os.environ.get("G_M4_NEW", "4"))

t0 = time.time()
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
print(f"[probe] loaded {LAYERS}L ({time.time()-t0:.0f}s) | prompt {T} tok | new {NEW}")

# ---- eager baseline (identical to G-M4-3) ----
def eager_static_steps(prompt_ids, n):
    cache = it.memory.StaticKVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                                    T + n + 4, it.dtype.bfloat16, f"mars:{IDX}")
    out = model.forward(input_ids=it.from_torch(prompt_ids), past_key_values=cache, use_cache=True)
    nxt = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
    toks = [int(nxt)]
    for _ in range(n - 1):
        out = model.forward(input_ids=it.from_torch(nxt), past_key_values=cache, use_cache=True)
        nxt = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
        toks.append(int(nxt))
    return toks, cache

toks_ref, cache_ref = eager_static_steps(pids, NEW)
cache_ref.release()
print(f"[probe] eager static: {toks_ref}")

# ---- hybrid: ic segments captured, attention EAGER ----
cache = it.memory.StaticKVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                                T + NEW + 4, it.dtype.bfloat16, f"mars:{IDX}")
decoder = shim.CapturedStaticDecoder(model, cache, device_index=IDX)
out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
nxt = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
toks_cap_first = int(nxt)
t2 = time.time()
decoder.capture()
capture_s = time.time() - t2
print(f"[probe] capture(eager-attn): {capture_s:.1f}s | states={sum(1 for s in decoder.states().values() if s == 'READY')}/{len(decoder.states())}")

lg = decoder.step(int(nxt))
real_torch.cuda.synchronize(IDX)
tok_replay1 = int(lg.to_torch()[:, -1].argmax(-1))
h_norm = float(decoder.h.to_torch().float().norm())
lg_nan = int(real_torch.isnan(lg.to_torch().float()).sum())
print(f"[probe] replay step1 token {tok_replay1} (eager: {toks_ref[1]}) | h_norm={h_norm:.3e} logits_nan={lg_nan}")

toks_cap = [tok_replay1]
for _ in range(NEW - 2):
    lg = decoder.step(int(lg.to_torch()[:, -1].argmax(-1)))
    real_torch.cuda.synchronize(IDX)
    toks_cap.append(int(lg.to_torch()[:, -1].argmax(-1)))

cap_tail = [toks_cap_first] + toks_cap
ref_tail = toks_ref[1:]
parity = cap_tail[: len(ref_tail)] == ref_tail[: len(cap_tail)]
print(f"[probe] captured tokens: {cap_tail}")
print(f"[probe] PROBE VERDICT: parity_with_eager_attn={parity} "
      f"({'torch-capture semantics ARE the parity break' if parity else 'corruption elsewhere (ic segments/stitch)'})")
result = {
    "probe": "G-M4-3-eager-attn", "parity": parity,
    "tokens_eager": ref_tail, "tokens_captured": cap_tail,
    "logits_nan": lg_nan, "h_norm": h_norm,
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
sys.exit(0 if parity else 1)
