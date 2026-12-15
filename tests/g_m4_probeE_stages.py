"""PROBE E — exact stage-by-stage diff of layer-0 attention:
decoder segment math (seg_proj + attn_seg) vs the shim eager module math,
on the SAME post-prefill state. Reports max|d| at each stage; the first
non-zero stage is the parity break.
"""
import json
import os
import sys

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
L, H, KV, HD = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
layer0 = model.model.layers[0]
attn0 = layer0.self_attn


def d(a, b, name):
    ta = a.to_torch() if hasattr(a, "to_torch") else a
    tb = b.to_torch() if hasattr(b, "to_torch") else b
    m = float((ta.float() - tb.float()).abs().max())
    print(f"[probeE] {name:<28} max|d|={m:.4e} shape={tuple(ta.shape)}")
    return m


# fresh cache + prefill (deterministic)
cache = it.memory.StaticKVCache(LAYERS, KV, HD, T + 8, it.dtype.bfloat16, f"mars:{IDX}")
out = model.forward(input_ids=it.from_torch(pids), past_key_values=cache, use_cache=True)
nxt = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
step_tok = int(nxt)
t = cache.seq_length(0)
print(f"[probeE] prefill T={T} seq_len={t} step token={step_tok}")

# ===== decoder-math path (replicates CapturedStaticDecoder exactly) =====
W = lambda tt: from_torch(tt) if not isinstance(tt, it.Tensor) else tt
h = it.empty(1, cfgd["hidden_size"], dtype=it.dtype.bfloat16, device=f"mars:{IDX}")
tokb = it.empty(1, dtype=it.dtype.int64, device=f"mars:{IDX}")
tokb.to_torch().fill_(step_tok)
_C.embedding_(h._u, tokb._u, W(model.model.embed_tokens.weight)._u)
d(h.to_torch(), model.model.embed_tokens(from_torch(tokb.to_torch())).to_torch(), "embedding")

ln = it.empty(1, cfgd["hidden_size"], dtype=it.dtype.bfloat16, device=f"mars:{IDX}")
_C.rms_norm_(ln._u, h._u, W(layer0.input_layernorm.weight)._u, cfg.rms_norm_eps)
d(ln.to_torch(), layer0.input_layernorm(h).to_torch(), "ln1")

q2 = it.empty(1, H * HD, dtype=it.dtype.bfloat16, device=f"mars:{IDX}")
_C.matmul_(q2._u, ln._u, W(attn0.q_proj.weight)._u, 1.0)
d(q2.to_torch(), attn0.q_proj(ln).to_torch(), "q_proj")

# q_norm: decoder seg_proj does rms over the whole (1, H*HD) row; module does per-head
q2n_global = it.empty(1, H * HD, dtype=it.dtype.bfloat16, device=f"mars:{IDX}")
_C.rms_norm_(q2n_global._u, q2._u, W(attn0.q_norm.weight)._u, cfg.rms_norm_eps)
q_mod = attn0.q_norm(q2).to_torch().view(1, H, HD)
d(q2n_global.to_torch().view(1, H, HD), q_mod, "q_norm global-vs-perhead")

# rope tables vs model rotary
max_len = cache.max_seq_len
inv = (1.0 / (cfg.rope_theta ** (_torch.arange(0, HD, 2, dtype=_torch.int64).float() / HD))).to(IDX and "cuda" or "cuda")
pos = _torch.arange(max_len, device="cuda").float()
tab = _torch.cat((pos[:, None] * inv[None, :], pos[:, None] * inv[None, :]), -1)
cos_tab, sin_tab = tab.cos().to(_torch.bfloat16), tab.sin().to(_torch.bfloat16)
cos_e, sin_e = model.model.rotary_emb(from_torch(_torch.zeros(1, 1, dtype=_torch.int64).cuda() + t), max_len)
print(f"[probeE] cos@t decoder={cos_tab[t].float().flatten()[:4].tolist()} eager={cos_e.to_torch().float().flatten()[:4].tolist()}")

# ===== eager module attention output for this step =====
ln_e = layer0.input_layernorm(h)
pos_emb = model.model.rotary_emb(from_torch(_torch.full((1, 1), t, dtype=_torch.int64).cuda()), max_len)
attn_out_e = attn0(ln_e, pos_emb, None, cache)   # appends k/v at t and attends (narrow views)
d(attn_out_e.to_torch(), attn_out_e.to_torch(), "sanity-self")

# ===== decoder attn_seg math (per-head rn, padded arena + mask) =====
def rn(x, w):
    xf = x.float()
    return (w.to_torch() * (xf * _torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps))).to(x.dtype)


qv = q2.to_torch().view(1, H, 1, HD)
q4 = rn(qv, W(attn0.q_norm.weight))
cos_step = cos_tab[t:t + 1].view(1, 1, 1, HD)
sin_step = sin_tab[t:t + 1].view(1, 1, 1, HD)
q_rot = q4 * cos_step + shim.rh_t(q4) * sin_step

mask = _torch.zeros(1, 1, 1, max_len, device="cuda", dtype=_torch.bfloat16)
mask[:, :, :, t + 1:] = _torch.finfo(_torch.bfloat16).min

k_full = cache._k[0].to_torch()
v_full = cache._v[0].to_torch()
n_rep = H // KV
kr = k_full[:, :, None, :, :].expand(1, KV, n_rep, max_len, HD).reshape(1, KV * n_rep, max_len, HD)
vr = v_full[:, :, None, :, :].expand(1, KV, n_rep, max_len, HD).reshape(1, KV * n_rep, max_len, HD)
sc = _torch.matmul(q_rot, kr.transpose(2, 3)) * (HD ** -0.5) + mask
p = _torch.nn.functional.softmax(sc, dim=-1, dtype=_torch.float32).to(q_rot.dtype)
ao = _torch.matmul(p, vr).transpose(1, 2).contiguous().view(1, H * HD)

# eager-equivalent recompute on the SAME arena using narrow views (reference math)
q_e = attn0.q_norm(attn0.q_proj(ln_e).view(1, 1, H, HD)).transpose(1, 2)
k_e = attn0.k_norm(attn0.k_proj(ln_e).view(1, 1, KV, HD)).transpose(1, 2)
v_e = attn0.v_proj(ln_e).view(1, 1, KV, HD).transpose(1, 2)
q_er, k_er = shim._apply_rotary_pos_emb(q_e, k_e, cos_e, sin_e)
k_n, v_n = cache.update(0, k_er, v_e)            # appends at t, returns narrow views
kk = shim._repeat_kv(k_n, H // KV)
vv = shim._repeat_kv(v_n, H // KV)
ref = shim._eager_attention(q_er, kk, vv, None, HD ** -0.5, q_er.to_torch().dtype)
ref = ref.reshape(1, H * HD)
d(ao, ref.to_torch() if hasattr(ref, "to_torch") else ref, "L0 attn out (seg vs ref)")

# component diffs against the eager module's internals
d(q_rot, q_er.to_torch(), "L0 q_rot (seg vs eager)")
print("[probeE] k arena [0, t] (just-appended): decoder-math vs eager-math")
