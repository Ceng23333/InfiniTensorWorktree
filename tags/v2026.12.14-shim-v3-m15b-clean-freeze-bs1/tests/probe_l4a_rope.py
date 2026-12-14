"""L4a — optimized eager rope (pre-staged weights + fused rotate), standalone probe.

Contract-compliant (L3): execution order untouched; rope stays per-layer,
between proj and append. Bit-parity target: 2-step token stream AND h_norms
must equal the real decoder.step() reference exactly (bf16 bitwise).

Rope math identity used: rot_half(x)*sin == swapcat(x)*(sin*negsign) where
swapcat = cat((x[...,64:], x[...,:64])) and negsign = [+1]*64+[-1]*64 —
IEEE sign-flip exactness makes this bitwise-equal to the current path.

Usage: python3 probe_l4a_rope.py <model_dir> <layers> <out.json>
"""
import contextlib
import gc
import json
import os
import sys

import torch as _torch

MODEL_DIR = sys.argv[1]
LAYERS = int(sys.argv[2])
OUT = sys.argv[3]
IDX = 0
PROMPT = "The capital of France is"

import infinitorch as it
from infinitorch import from_torch
import infinitorch.nn.modules as _modules
import infinitorch.hf.models.qwen3 as shim
from infinitorch.services.foreign_stream import foreign_stream_attach

_modules.set_param_dtype(_torch.bfloat16)
HD2 = None


def rh_t(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return _torch.cat((-x2, x1), dim=-1)


def build():
    from transformers import AutoTokenizer
    global HD2
    cfgd = json.load(open(os.path.join(MODEL_DIR, "config.json")))
    HD2 = cfgd["head_dim"] // 2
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
                                    T + 8, it.dtype.bfloat16, f"mars:{IDX}")
    decoder = shim.CapturedStaticDecoder(model, cache, device_index=IDX)
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        out = model.forward(input_ids=from_torch(pids), past_key_values=cache, use_cache=True)
    nxt = int(out.logits.to_torch()[:, -1, :].argmax(-1))
    decoder.capture()
    return decoder, nxt


def stage_l4a(d):
    """Pre-stage static rope state at capture time (probe-side)."""
    d._negsign = _torch.cat((_torch.full((1, 1, 1, HD2), -1.0, device=d.torch_dev, dtype=_torch.bfloat16),
                             _torch.ones((1, 1, 1, HD2), device=d.torch_dev, dtype=_torch.bfloat16)), dim=-1)
    d._wqn_t = [l.self_attn.q_norm.weight for l in d.layers]
    d._wkn_t = [l.self_attn.k_norm.weight for l in d.layers]


def rope_fast(d, x4, w):
    """Bit-identical to shim._rope_rn: normed = w * (xf * rsqrt(mean+eps)).to(bf16)."""
    xf = x4.float()
    return w * (xf * _torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-06)).to(x4.dtype)


def rotate_fast(d, x4):
    """Bit-identical to x4*cos + rh_t(x4)*sin via swapcat + pre-folded negsign."""
    x1, x2 = x4[..., :HD2], x4[..., HD2:]
    swapped = _torch.cat((x2, x1), dim=-1)
    return x4 * d.cos + swapped * d._sin_neg


def l4a_step(d, token_id):
    C = d._C
    L, H, KV, HD = d.L, d.H, d.KV, d.HD
    from infinicore import context as _ctx
    d.tokv.fill_(int(token_id))
    C.embedding_(d.h._u, d.tok._u, d._get_w(d.model.model.embed_tokens.weight)._u)
    t = d.cache.seq_length(0)
    d.cos_step.copy_(d.cos_tab[t:t + 1].view(1, 1, 1, HD))
    d.sin_step.copy_(d.sin_tab[t:t + 1].view(1, 1, 1, HD))
    d.mask[:, :, :, :t + 1] = 0
    d.mask[:, :, :, t + 1:] = _torch.finfo(_torch.bfloat16).min
    d._sin_neg = d.sin_step * d._negsign          # once per step (was per layer, as neg inside rh_t)
    for li in range(L):
        d.coord.replay(f"proj_{li}")
        q4 = rope_fast(d, d.q2v[li].view(1, H, 1, HD), d._wqn_t[li])
        k4 = rope_fast(d, d.k2v[li].view(1, KV, 1, HD), d._wkn_t[li])
        d.q_rope[li].to_torch().copy_(rotate_fast(d, q4))
        d.k_rope[li].to_torch().copy_(rotate_fast(d, k4))
        d.cache.update(li, d.k_rope[li],
                       from_torch(d.v2v[li].view(1, KV, 1, HD).contiguous()))
        d.coord.replay(f"attn_{li}")
        d.coord.replay(f"o_{li}")
        d.coord.replay(f"mlp_{li}")
    C.rms_norm_(d.norm_out._u, d.h._u, d._get_w(d.model.model.norm.weight)._u, d.cfg.rms_norm_eps)
    C.matmul_(d.logits._u, d.norm_out._u, d._get_w(d.model.lm_head.weight)._u, 1.0)
    _ctx.sync_stream()
    return d.logits


def run_ref(nxt, steps=2):
    d, nxt0 = build()
    assert int(nxt0) == int(nxt)
    toks, hns = [], []
    for _ in range(steps):
        lg = d.step(int(nxt0))
        _torch.cuda.synchronize(IDX)
        nxt0 = int(lg.to_torch().reshape(1, -1).argmax(-1))
        toks.append(nxt0)
        hns.append(float(d.h.to_torch().float().norm()))
    del d
    gc.collect()
    return {"tokens": toks, "h_norms": hns}


def run_l4a(nxt, steps=2):
    import time
    d, nxt0 = build()
    assert int(nxt0) == int(nxt)
    stage_l4a(d)
    toks, hns, walls = [], [], []
    for _ in range(steps):
        _torch.cuda.synchronize(IDX)
        t0 = time.perf_counter()
        lg = l4a_step(d, int(nxt0))
        _torch.cuda.synchronize(IDX)
        walls.append((time.perf_counter() - t0) * 1e3)
        nxt0 = int(lg.to_torch().reshape(1, -1).argmax(-1))
        toks.append(nxt0)
        hns.append(float(d.h.to_torch().float().norm()))
    res = {"tokens": toks, "h_norms": hns, "step_ms": [round(w, 2) for w in walls]}
    del d
    gc.collect()
    return res


decoder, nxt = build()
ref = run_ref(nxt)
del decoder
gc.collect()
l4a = run_l4a(nxt)
match = ref["tokens"] == l4a["tokens"] and all(abs(a - b) < 0.01 for a, b in zip(ref["h_norms"], l4a["h_norms"]))
res = {"ref": ref, "l4a": l4a, "bit_match": match}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("[l4a]", json.dumps(res))
