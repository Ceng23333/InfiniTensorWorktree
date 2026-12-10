"""M7 profiler — per-stage cost structure of the captured decode step.

Builds CapturedStaticDecoder on the given model, wraps coordinator replays
with per-segment-class timers, runs N decode steps; emits a per-stage ms/tok
matrix plus the eager-stitch fraction. Usage:
    m7_profile.py <model_dir> <layers> <new_tokens> <out.json>
"""
import contextlib
import json
import os
import statistics
import sys
import time

import torch as real_torch
from transformers import AutoTokenizer

MODEL_DIR = sys.argv[1]
LAYERS = int(sys.argv[2])
NEW = int(sys.argv[3])
OUT = sys.argv[4] if len(sys.argv) > 4 else "artifacts/m7_profile.json"
IDX = 0
PROMPT = "The capital of France is"

import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
from infinitorch.services.foreign_stream import foreign_stream_attach

_modules.set_param_dtype(real_torch.bfloat16)
cfgd = json.load(open(os.path.join(MODEL_DIR, "config.json")))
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
idxp = os.path.join(MODEL_DIR, "model.safetensors.index.json")
shards = sorted(set(json.load(open(idxp))["weight_map"].values())) if os.path.exists(idxp) else ["model.safetensors"]
for shard in shards:
    with safe_open(os.path.join(MODEL_DIR, shard), framework="pt", device="cpu") as f:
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
pids = tok(PROMPT, return_tensors="pt").input_ids.cuda(IDX)
T = int(pids.shape[1])

cache = it.memory.StaticKVCache(LAYERS, cfg.num_key_value_heads, cfg.head_dim,
                                T + NEW + 4, it.dtype.bfloat16, f"mars:{IDX}")
decoder = shim.CapturedStaticDecoder(model, cache, device_index=IDX)
with contextlib.redirect_stdout(open(os.devnull, "w")):
    out = model.forward(input_ids=from_torch(pids), past_key_values=cache, use_cache=True)
nxt = int(out.logits.to_torch()[:, -1, :].argmax(-1))
t0 = time.perf_counter()
decoder.capture()
capture_s = time.perf_counter() - t0

# ---- instrument: wrap coordinator.replay to time segment classes ----
stage_us = {}
_prev = {}
_orig_replay = decoder.coord.replay


def timed_replay(*names):
    t = time.perf_counter()
    _orig_replay(*names)
    dt = (time.perf_counter() - t) * 1e6
    for n in names:
        cls = n.split("_")[0]
        stage_us.setdefault(cls, []).append(dt)


decoder.coord.replay = timed_replay

# ---- run steps; per-step segment deltas by call count ----
per_step_stage = []
for step_i in range(NEW):
    for k, v in stage_us.items():
        _prev[k] = len(v)
    t_step = time.perf_counter()
    lg = decoder.step(nxt)
    real_torch.cuda.synchronize(IDX)
    wall = (time.perf_counter() - t_step) * 1e3
    nxt = int(lg.to_torch().reshape(1, -1).argmax(-1))
    row = {}
    for k, v in stage_us.items():
        start = _prev.get(k, 0)
        row[k] = sum(v[start:]) / 1e3
    row["wall_ms"] = wall
    per_step_stage.append(row)

half = per_step_stage[len(per_step_stage) // 2:]
keys = [k for k in half[0] if k != "wall_ms"]
agg = {k: round(statistics.mean(s[k] for s in half), 3) for k in keys}
wall_ms = round(statistics.mean(s["wall_ms"] for s in half), 2)
seg_total = round(sum(agg.values()), 3)
res = {
    "model": MODEL_DIR, "layers": LAYERS, "new_tokens": NEW,
    "capture_s": round(capture_s, 2),
    "steps_profiled": len(half),
    "wall_ms_per_tok": wall_ms,
    "segment_ms_per_tok": agg,
    "segment_total_ms": seg_total,
    "eager_stitch_ms_per_tok": round(wall_ms - seg_total, 3),
    "eager_fraction": round(1 - seg_total / wall_ms, 3),
    "verdict": "OK",
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("[m7]", json.dumps(res))
