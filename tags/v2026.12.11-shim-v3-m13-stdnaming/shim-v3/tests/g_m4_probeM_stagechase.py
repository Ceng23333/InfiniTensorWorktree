"""PROBE M — stage-chase through the REAL decoder layer-0 execution.

Runs decoder.step's exact L0 ops in sequence on the real ic buffers (with the
coordinator patched to eager), and after EVERY stage compares the ic buffer's
values against a pure-torch replica chained from the previous stage's ic reads.
Prints max|d| per stage; the first big diff is the defect stage.
NOTE: run with the tree patched (norm-axis fix applied).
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
layer0 = model.model.layers[0]
attn0 = layer0.self_attn


def rmsn(x2d, w, eps):
    xf = x2d.float()
    return (w.float() * (xf * _torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))).to(x2d.dtype)


def rh(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return _torch.cat((-x2, x1), dim=-1)


cache = it.memory.StaticKVCache(LAYERS, KV, HD, T + 10, it.dtype.bfloat16, "mars:0")
with contextlib.redirect_stdout(io.StringIO()):
    out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
step_tok = int(out.logits.to_torch()[:, -1].argmax(-1))
t = cache.seq_length(0)
print(f"[probeM] prefill T={T} seq_len={t} step_tok={step_tok}")

decoder = shim.CapturedStaticDecoder(model, cache, device_index=0)


def D(icbuf, ref, name):
    a = icbuf.to_torch().float().reshape(-1)
    b = ref.float().reshape(-1)
    d = float((a - b).abs().max())
    flag = "  <-- DIVERGES" if d > 0.05 else ""
    print(f"[probeM] {name:<34} max|d|={d:.4e}{flag}")
    return d


# --- replicate step() prelude on the real decoder buffers ---
decoder.tokv.fill_(step_tok)
_C.embedding_(decoder.h._u, decoder.tok._u, from_torch(model.model.embed_tokens.weight)._u)
h_r = _torch.nn.functional.embedding(_torch.tensor([step_tok], device="cuda"), model.model.embed_tokens.weight)
D(decoder.h, h_r, "embedding")

t_cur = cache.seq_length(0)
cos_t = decoder.cos_tab[t_cur:t_cur + 1].view(1, 1, 1, HD)
sin_t = decoder.sin_tab[t_cur:t_cur + 1].view(1, 1, 1, HD)

ln_ic = decoder.ln[0]
_C.rms_norm_(ln_ic._u, decoder.h._u, from_torch(layer0.input_layernorm.weight)._u, EPS)
ln_r = rmsn(h_r, layer0.input_layernorm.weight, EPS)
D(ln_ic, ln_r, "ln1")

q2_ic = decoder.q2[0]
_C.matmul_(q2_ic._u, ln_ic._u, from_torch(attn0.q_proj.weight)._u, 1.0)
q2_r = ln_r @ attn0.q_proj.weight
D(q2_ic, q2_r, "q_proj")

k2_ic = decoder.k2[0]
_C.matmul_(k2_ic._u, ln_ic._u, from_torch(attn0.k_proj.weight)._u, 1.0)
k2_r = ln_r @ attn0.k_proj.weight
D(k2_ic, k2_r, "k_proj")

v2_ic = decoder.v2[0]
_C.matmul_(v2_ic._u, ln_ic._u, from_torch(attn0.v_proj.weight)._u, 1.0)
v2_r = ln_r @ attn0.v_proj.weight
D(v2_ic, v2_r, "v_proj")

# --- attn_seg math replicated, chained from ic reads ---
qv = q2_ic.to_torch().view(1, H, 1, HD)
q4_r = rmsn(qv.view(H, HD), attn0.q_norm.weight, EPS).view(1, H, 1, HD)
kv = k2_ic.to_torch().view(1, KV, 1, HD)
k4_r = rmsn(kv.view(KV, HD), attn0.k_norm.weight, EPS).view(1, KV, 1, HD)
q_rot_r = q4_r * cos_t + rh(q4_r) * sin_t
k_rot_r = k4_r * cos_t + rh(k4_r) * sin_t

# run the real attn_seg (coordinator patched eager)
decoder.coord.replay("attn_0")
real_torch.cuda.synchronize(0)
D(decoder.q_rope[0], q_rot_r, "q_rope (attn_seg write)")
D(decoder.k_rope[0], k_rot_r, "k_rope (attn_seg write)")

# append (same call as step())
cache.update(0, decoder.k_rope[0], from_torch(decoder.v2v[0].view(1, KV, 1, HD).contiguous()))
k_arena = cache._k[0].to_torch()
v_arena = cache._v[0].to_torch()
D(k_arena[:, :, t_cur, :], k_rot_r, "arena k[t] after update")

mask = decoder.mask.clone()
n_rep = H // KV
kr = k_arena[:, :, None, :, :].expand(1, KV, n_rep, cache.max_seq_len, HD).reshape(1, H, cache.max_seq_len, HD)
vr = v_arena[:, :, None, :, :].expand(1, KV, n_rep, cache.max_seq_len, HD).reshape(1, H, cache.max_seq_len, HD)
sc = _torch.matmul(q_rot_r, kr.transpose(2, 3)) * (HD ** -0.5) + mask
p = _torch.nn.functional.softmax(sc, dim=-1, dtype=_torch.float32).to(q_rot_r.dtype)
ao_r = _torch.matmul(p, vr).transpose(1, 2).contiguous().view(1, H * HD)
D(decoder.attn_out[0], ao_r, "attn_out")

# o segment
_C.matmul_(decoder.o_out[0]._u, decoder.attn_out[0]._u, from_torch(attn0.o_proj.weight)._u, 1.0)
o_r = ao_r @ attn0.o_proj.weight
D(decoder.o_out[0], o_r, "o_proj")

_C.add_(decoder.h._u, decoder.h._u, decoder.o_out[0]._u)
h_r = h_r + o_r
D(decoder.h, h_r, "residual h after attn")

# mlp segment
_C.rms_norm_(decoder.ln2[0]._u, decoder.h._u, from_torch(layer0.post_attention_layernorm.weight)._u, EPS)
ln2_r = rmsn(h_r, layer0.post_attention_layernorm.weight, EPS)
D(decoder.ln2[0], ln2_r, "ln2")
_C.matmul_(decoder.gate[0]._u, decoder.ln2[0]._u, from_torch(layer0.mlp.gate_proj.weight)._u, 1.0)
_C.matmul_(decoder.up[0]._u, decoder.ln2[0]._u, from_torch(layer0.mlp.up_proj.weight)._u, 1.0)
_C.silu_(decoder.act[0]._u, decoder.gate[0]._u)
_C.mul_(decoder.act[0]._u, decoder.act[0]._u, decoder.up[0]._u)
act_r = (_torch.nn.functional.silu((ln2_r @ layer0.mlp.gate_proj.weight).float()).to(_torch.bfloat16)
         * (ln2_r @ layer0.mlp.up_proj.weight))
D(decoder.act[0], act_r, "silu*up")
_C.matmul_(decoder.mlp_out[0]._u, decoder.act[0]._u, from_torch(layer0.mlp.down_proj.weight)._u, 1.0)
mo_r = act_r @ layer0.mlp.down_proj.weight
D(decoder.mlp_out[0], mo_r, "down_proj")
_C.add_(decoder.h._u, decoder.h._u, decoder.mlp_out[0]._u)
h_r = h_r + mo_r
D(decoder.h, h_r, "h after mlp")
print(f"[probeM] done; replica h_norm={float(h_r.float().norm()):.3f} decoder h_norm={float(decoder.h.to_torch().float().norm()):.3f}")
