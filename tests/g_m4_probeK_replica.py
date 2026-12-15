"""PROBE K — pure-torch replica of CapturedStaticDecoder step-1 math.

Replicates the decoder's layer math in plain torch (no shim ops), stage by
stage, and compares against:
  (a) the actual decoder ic buffers (dbg2 norms), and
  (b) the eager module path (module-hooked norms).
The first stage where replica==decoder but replica!=eager is the defect.
"""
import contextlib
import io
import json
import os
import re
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
IDX = 0
LAYERS = 8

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
H, KV, HD = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
HID = cfgd["hidden_size"]
EPS = cfg.rms_norm_eps

# --- eager module hooks (norms of outputs per layer) ---
rec = {}


def _norm(x):
    t = x.to_torch() if hasattr(x, "to_torch") else x
    return float(t.float().norm())


def hook():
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
        wrap(layer.mlp, f"{li}.mlp")


hook()

# --- fresh cache, prefill, then run decoder step1 with dbg2 capture ---
cache = it.memory.StaticKVCache(LAYERS, KV, HD, T + 10, it.dtype.bfloat16, "mars:0")
with contextlib.redirect_stdout(io.StringIO()):
    out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
step_tok = int(out.logits.to_torch()[:, -1].argmax(-1))
t = cache.seq_length(0)

decoder = shim.CapturedStaticDecoder(model, cache, device_index=0)
os.environ["IT_DBG2"] = "1"
buf = io.StringIO()
_real_stdout = sys.stdout
sys.stdout = buf
lg = decoder.step(step_tok)
sys.stdout = _real_stdout
real_torch.cuda.synchronize(0)
dbg = {}
for line in buf.getvalue().splitlines():
    m = re.search(r"L(\d+) (attn_out|o_out|mlp_out) norm=([0-9.e+-]+) (?:.*h norm=([0-9.e+-]+))?", line)
    if m:
        dbg[(int(m.group(1)), m.group(2))] = float(m.group(3))
        if m.group(4):
            dbg[(int(m.group(1)), m.group(2) + "_h")] = float(m.group(4))
tok_dec = int(lg.to_torch()[:, -1].argmax(-1))
h_norm_dec = float(decoder.h.to_torch().float().norm())
print(f"[probeK] prefill T={T} seq_len={t} step_tok={step_tok} | decoder token={tok_dec} h_norm={h_norm_dec:.3f}")

# --- eager reference step (module path) on an identical fresh cache ---
cache2 = it.memory.StaticKVCache(LAYERS, KV, HD, T + 10, it.dtype.bfloat16, "mars:0")
with contextlib.redirect_stdout(io.StringIO()):
    model.forward(input_ids=it.from_torch(pids), past_key_values=cache2, use_cache=True)
rec.clear()
out2 = model.forward(input_ids=it.from_torch(_torch.tensor([[step_tok]]).cuda(0)),
                     past_key_values=cache2, use_cache=True)
tok_eager = int(out2.logits.to_torch()[:, -1].argmax(-1))
print(f"[probeK] eager token={tok_eager}")

# --- pure-torch replica of the decoder math (all-eager semantics) ---
dev = "cuda"
w_emb = model.model.embed_tokens.weight          # (V, HID)
inv = (1.0 / (cfg.rope_theta ** (_torch.arange(0, HD, 2, dtype=_torch.int64).float() / HD))).to(dev)
max_len = cache.max_seq_len
pos = _torch.arange(max_len, device=dev).float()
tab = _torch.cat((pos[:, None] * inv[None, :], pos[:, None] * inv[None, :]), -1)
cos_tab, sin_tab = tab.cos().to(_torch.bfloat16), tab.sin().to(_torch.bfloat16)


def rmsn(x2d, w, eps):
    xf = x2d.float()
    return (w.float() * (xf * _torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))).to(x2d.dtype)


def rh(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return _torch.cat((-x2, x1), dim=-1)


h = _torch.nn.functional.embedding(_torch.tensor([step_tok], device=dev), w_emb)
mask = _torch.zeros(1, 1, 1, max_len, device=dev, dtype=_torch.bfloat16)
mask[..., : t + 1] = 0
mask[..., t + 1:] = _torch.finfo(_torch.bfloat16).min
cs = cos_tab[t:t + 1].view(1, 1, 1, HD)
sn = sin_tab[t:t + 1].view(1, 1, 1, HD)

print(f"[probeK] stage norms: replica vs decoder-dbg2 vs eager-module")
print(f"{'L':>2} {'attn_out R/D':>18} {'o/h R/D':>18} {'mlp/h R/D':>18} {'attnE':>8} {'mlpE':>8}")
for li in range(LAYERS):
    layer = model.model.layers[li]
    ln = rmsn(h, layer.input_layernorm.weight, EPS)
    q2 = ln @ layer.self_attn.q_proj.weight
    k2 = ln @ layer.self_attn.k_proj.weight
    v2 = ln @ layer.self_attn.v_proj.weight
    q4 = rmsn(q2.view(H, HD), layer.self_attn.q_norm.weight, EPS).view(1, H, 1, HD)
    k4 = rmsn(k2.view(KV, HD), layer.self_attn.k_norm.weight, EPS).view(1, KV, 1, HD)
    q_rot = q4 * cs + rh(q4) * sn
    k_rot = k4 * cs + rh(k4) * sn
    kf = cache._k[li].to_torch().clone()
    vf = cache._v[li].to_torch().clone()
    kf[:, :, t, :] = k_rot[:, :, 0, :]
    vf[:, :, t, :] = v2.view(KV, HD)
    n_rep = H // KV
    kr = kf[:, :, None, :, :].expand(1, KV, n_rep, max_len, HD).reshape(1, H, max_len, HD)
    vr = vf[:, :, None, :, :].expand(1, KV, n_rep, max_len, HD).reshape(1, H, max_len, HD)
    sc = _torch.matmul(q_rot, kr.transpose(2, 3)) * (HD ** -0.5) + mask
    p = _torch.nn.functional.softmax(sc, dim=-1, dtype=_torch.float32).to(q_rot.dtype)
    ao = _torch.matmul(p, vr).reshape(1, H * HD)
    o = ao @ layer.self_attn.o_proj.weight
    h = h + o
    ln2 = rmsn(h, layer.post_attention_layernorm.weight, EPS)
    g = ln2 @ layer.mlp.gate_proj.weight
    u = ln2 @ layer.mlp.up_proj.weight
    act = _torch.nn.functional.silu(g.float()).to(_torch.bfloat16) * u
    mo = act @ layer.mlp.down_proj.weight
    h = h + mo
    print(f"{li:>2} {_norm(ao):>8.3f}/{dbg.get((li,'attn_out'),float('nan')):<8.3f} "
          f"{_norm(o):>8.3f}/{dbg.get((li,'o_out'),float('nan')):<8.3f} "
          f"{_norm(mo):>8.3f}/{dbg.get((li,'mlp_out'),float('nan')):<8.3f} "
          f"{rec.get(f'{li}.attn', float('nan')):>8.3f} {rec.get(f'{li}.mlp', float('nan')):>8.3f}")

print(f"[probeK] replica h_norm={_norm(h):.3f} vs decoder {h_norm_dec:.3f}")
