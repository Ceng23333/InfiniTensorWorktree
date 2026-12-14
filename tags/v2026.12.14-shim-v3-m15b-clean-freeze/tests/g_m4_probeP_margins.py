"""PROBE P — top-2 logit margins at each greedy step, eager vs captured, 56L.
Attribution for the single-token divergence at the last step: if the top-2 gap
is within bf16 GEMM noise, the divergence is the recorded M5a near-tie class,
not a correctness defect."""
import contextlib
import io
import json
import os
import sys

import torch as _torch
import torch as real_torch

MODEL_DIR = os.environ.get("QWEN32B_DIR", "/private/zenghua/Qwen3-32B")
LAYERS = 56
NEW = 16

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
pids = tok("The capital of France is", return_tensors="pt").input_ids.cuda(0)
T = int(pids.shape[1])


def top2(lg):
    t = lg.reshape(-1).float()
    v, i = t.topk(2)
    return int(i[0]), int(i[1]), float(v[0] - v[1])


# ---- eager with per-step top-2 ----
cache = it.memory.StaticKVCache(LAYERS, cfg.num_key_value_heads, cfg.head_dim, T + NEW + 4,
                                it.dtype.bfloat16, "mars:0")
with contextlib.redirect_stdout(io.StringIO()):
    out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
lg = out.logits.to_torch()
nxt = int(lg[:, -1, :].argmax(-1))
eager_steps = []
for s in range(NEW - 1):
    lg = model.forward(input_ids=it.from_torch(_torch.tensor([[nxt]]).cuda(0)),
                       past_key_values=cache, use_cache=True).logits.to_torch()
    a, b, gap = top2(lg[:, -1, :])
    eager_steps.append((nxt, a, b, gap))
    nxt = a
cache.release()
print("[probeK-P] eager steps (token, runnerup, gap):")
for s, (tkn, a, b, gap) in enumerate(eager_steps):
    print(f"  step{s+1}: tok={tkn} 2nd={a} gap={gap:.3f}")

# ---- captured with per-step top-2 ----
cache = it.memory.StaticKVCache(LAYERS, cfg.num_key_value_heads, cfg.head_dim, T + NEW + 4,
                                it.dtype.bfloat16, "mars:0")
with contextlib.redirect_stdout(io.StringIO()):
    out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
nxt = int(out.logits.to_torch()[:, -1, :].argmax(-1))
decoder = shim.CapturedStaticDecoder(model, cache, device_index=0)
decoder.capture()
lg = decoder.step(nxt)
for s in range(NEW - 1):
    lgt = lg.to_torch().reshape(1, -1)
    a, b, gap = top2(lgt)
    tkn = a
    print(f"  cap step{s+1}: tok={tkn} 2nd={b} gap={gap:.3f}")
    if s < NEW - 2:
        lg = decoder.step(int(lgt.argmax(-1)))
real_torch.cuda.synchronize(0)
