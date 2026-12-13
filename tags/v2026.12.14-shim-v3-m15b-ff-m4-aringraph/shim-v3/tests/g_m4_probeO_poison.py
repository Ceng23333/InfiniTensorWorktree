"""PROBE O — is the first eager GEMM after graph replays poisoned?
Run decoder.step (full capture + replays), then recompute the SAME tail
matmul repeatedly; if attempt #1 during/right-after the step is wrong but a
fresh recomputation is right (and stable), the eager-GEMM-after-replay
poisoning is confirmed. Also tests a dummy-GEMM workaround."""
import contextlib
import io
import json
import os
import sys

import torch as _torch
import torch as real_torch

MODEL_DIR = os.environ.get("QWEN32B_DIR", "/private/zenghua/Qwen3-32B")
LAYERS = 8

from transformers import AutoTokenizer
import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
from infinitorch.services.foreign_stream import foreign_stream_attach
from infinicore.lib import _infinicore as _C
from infinicore import context as _ctx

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
HID = cfgd["hidden_size"]
EPS = cfg.rms_norm_eps

cache = it.memory.StaticKVCache(LAYERS, cfg.num_key_value_heads, cfg.head_dim, T + 10,
                                it.dtype.bfloat16, "mars:0")
with contextlib.redirect_stdout(io.StringIO()):
    out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
step_tok = int(out.logits.to_torch()[:, -1].argmax(-1))
decoder = shim.CapturedStaticDecoder(model, cache, device_index=0)
decoder.capture()

lg1 = decoder.step(step_tok)
tok1 = int(lg1.to_torch()[:, -1].argmax(-1))
print(f"[probeO] step() logits: argmax={tok1} max={float(lg1.to_torch().float().max()):.3f}")

# recompute tail from the same h, attempts 1..4
for attempt in range(4):
    n_ic = it.empty(1, HID, dtype=it.dtype.bfloat16, device="mars:0")
    _C.rms_norm_(n_ic._u, decoder.h._u, from_torch(model.model.norm.weight)._u, EPS)
    lo = _torch.empty(1, cfgd["vocab_size"], dtype=_torch.bfloat16, device="cuda")
    _C.matmul_(from_torch(lo)._u, n_ic._u, from_torch(model.lm_head.weight)._u, 1.0)
    _ctx.sync_stream()
    am = int(lo.argmax(-1))
    print(f"[probeO] recompute #{attempt+1}: argmax={am} max={float(lo.float().max()):.3f} "
          f"nan={int(_torch.isnan(lo.float()).sum())}")

# dummy small GEMM then recompute
d1 = it.empty(1, 64, dtype=it.dtype.bfloat16, device="mars:0")
d2 = it.empty(1, 64, dtype=it.dtype.bfloat16, device="mars:0")
_C.matmul_(d1._u, d2._u, d2._u, 1.0)
n_ic = it.empty(1, HID, dtype=it.dtype.bfloat16, device="mars:0")
_C.rms_norm_(n_ic._u, decoder.h._u, from_torch(model.model.norm.weight)._u, EPS)
lo = _torch.empty(1, cfgd["vocab_size"], dtype=_torch.bfloat16, device="cuda")
_C.matmul_(from_torch(lo)._u, n_ic._u, from_torch(model.lm_head.weight)._u, 1.0)
_ctx.sync_stream()
print(f"[probeO] after dummy GEMM: argmax={int(lo.argmax(-1))} max={float(lo.float().max()):.3f}")
