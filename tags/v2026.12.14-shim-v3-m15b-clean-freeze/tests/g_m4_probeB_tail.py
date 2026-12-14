"""PROBE B — attribute G-M4-3 parity break: ic segments/stitch vs the step() tail.

Runs the hybrid decoder (ic segments captured, attention eager), then at step 1
recomputes norm+lm_head from the SAME decoder.h via the shim module path
(model.model.norm + model.lm_head, the M5a-proven eager route) and compares:
  - logits via raw C.matmul_ (decoder.step tail)      -> argmax_a
  - logits via shim modules on the same h             -> argmax_b
If argmax_b == eager reference, the bug is the raw tail (lm_head/rms_norm call);
if both are wrong, h itself diverges upstream (ic segment/stitch bug).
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
    self.capture_error = None
    return self


_co.TorchSegment.capture = _cap_eager
_co.TorchSegment.replay = lambda self: self._fn()

MODEL_DIR = os.environ.get("QWEN32B_DIR", "/private/zenghua/Qwen3-32B")
DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m4_probeB.json"
LAYERS = int(os.environ.get("SMOKE_LAYERS", "8"))
NEW = int(os.environ.get("G_M4_NEW", "2"))

t0 = time.time()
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
pids = tok("The capital of France is", return_tensors="pt").input_ids.cuda(IDX)
T = int(pids.shape[1])
print(f"[probeB] loaded {LAYERS}L ({time.time()-t0:.0f}s)")

# eager reference (2 steps only, for token comparison)
cache = it.memory.StaticKVCache(LAYERS, cfg.num_key_value_heads, cfg.head_dim,
                                T + NEW + 4, it.dtype.bfloat16, f"mars:{IDX}")
out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
nxt = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
out2 = model.forward(input_ids=it.from_torch(nxt), past_key_values=cache, use_cache=True)
lg_ref = out2.logits.to_torch()[:, -1, :].float()
tok_ref = int(lg_ref.argmax(-1))
cache.release()
print(f"[probeB] eager step1 token: {tok_ref}")

# hybrid captured decode from a FRESH cache with identical prefill
cache = it.memory.StaticKVCache(LAYERS, cfg.num_key_value_heads, cfg.head_dim,
                                T + NEW + 4, it.dtype.bfloat16, f"mars:{IDX}")
decoder = shim.CapturedStaticDecoder(model, cache, device_index=IDX)
out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
nxt = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
print(f"[probeB] prefill argmax: {int(nxt)}")
decoder.capture()

lg = decoder.step(int(nxt))
real_torch.cuda.synchronize(IDX)
lg_a = lg.to_torch()[:, -1].float()
tok_a = int(lg_a.argmax(-1))

# same h, shim module path for norm+lm_head
h_ic = from_torch(decoder.h.to_torch().contiguous())
n2 = model.model.norm(h_ic)
lg2 = model.lm_head(n2)
lg_b = lg2.to_torch()[:, -1].float()
tok_b = int(lg_b.argmax(-1))

d_ab = float((lg_a - lg_b).abs().max())
d_rb = float((lg_ref - lg_b).abs().max())
print(f"[probeB] step1 token raw-tail={tok_a} | shim-tail={tok_b} | eager-ref={tok_ref}")
print(f"[probeB] |logits_a-logits_b|max={d_ab:.3e} |logits_ref-logits_b|max={d_rb:.3e}")
print(f"[probeB] raw-tail top5: {lg_a.topk(5).indices.tolist()} vals {[round(v,2) for v in lg_a.topk(5).values.tolist()]}")
print(f"[probeB] shim-tail top5: {lg_b.topk(5).indices.tolist()} vals {[round(v,2) for v in lg_b.topk(5).values.tolist()]}")
verdict = ("BUG IN RAW TAIL (norm_out/lm_head C.matmul_)" if tok_b == tok_ref and tok_a != tok_ref
           else "h DIVERGES UPSTREAM (ic segments / stitch / prelude)" if tok_b != tok_ref
           else "NO BUG REPRODUCED HERE")
print(f"[probeB] VERDICT: {verdict}")
result = {"tok_raw_tail": tok_a, "tok_shim_tail": tok_b, "tok_eager_ref": tok_ref,
          "d_ab": d_ab, "d_rb": d_rb, "verdict": verdict}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
