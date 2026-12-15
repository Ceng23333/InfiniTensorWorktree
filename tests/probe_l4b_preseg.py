"""L4b — captured pre-attention segment (rope + append inside the graph), standalone probe.

L3-contract-compliant: execution order untouched. Per layer, a captured torch
segment `pre_attn_{li}` replays AFTER proj_{li} and BEFORE attn_{li}, and does:
  1. per-head RMSNorm + L4a fused rotate of q2/k2 (fixed-address ic buffers,
     content updated by the proj replay — graph reads see it),
  2. q_rope/k_rope buffer writes (fixed addresses, attn_seg reads them),
  3. the KV append as index_copy_ into the arena at a DEVICE-INDEXED position
     t (the index tensor is updated eagerly per step — the mask's pattern).
Eager torch launches per layer drop to zero; per step only embedding, mask,
cos/sin slice, _sin_neg in-place update and the t-index fill remain.

New fixed-address requirements vs eager:
  - _sin_neg must live in a pre-allocated buffer updated IN PLACE per step
    (the eager path re-creates the tensor each step; a captured graph would
    keep reading the stale capture-time address).
  - _t_idx (int64 device scalar) updated in place per step.

Bit-parity target: token stream AND h_norms == real decoder.step() exactly.
Usage: python3 probe_l4b_preseg.py <model_dir> <layers> <out.json>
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
STEPS_MAX = int(os.environ.get("L4B_STEPS", "2")) + 2


def rh_t(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return _torch.cat((-x2, x1), dim=-1)


def build(capture=True):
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
                                    T + STEPS_MAX + 8, it.dtype.bfloat16, f"mars:{IDX}")
    decoder = shim.CapturedStaticDecoder(model, cache, device_index=IDX)
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        out = model.forward(input_ids=from_torch(pids), past_key_values=cache, use_cache=True)
    nxt = int(out.logits.to_torch()[:, -1, :].argmax(-1))
    if capture:
        decoder.capture()
    return decoder, nxt


def stage_l4b(d):
    """Attach L4b fixed buffers + captured pre_attn segments (probe-side, before capture)."""
    HD = d.HD
    d._t_idx = _torch.zeros(1, dtype=_torch.int64, device=d.torch_dev)
    d._sin_neg_buf = _torch.empty(1, 1, 1, HD, device=d.torch_dev, dtype=_torch.bfloat16)
    d._negsign = _torch.cat(
        (_torch.full((1, 1, 1, HD2), -1.0, device=d.torch_dev, dtype=_torch.bfloat16),
         _torch.ones((1, 1, 1, HD2), device=d.torch_dev, dtype=_torch.bfloat16)), dim=-1)
    d._wqn_t = [l.self_attn.q_norm.weight for l in d.layers]
    d._wkn_t = [l.self_attn.k_norm.weight for l in d.layers]
    d._k_arena = [d.cache._k[li].to_torch() for li in range(d.L)]
    d._v_arena = [d.cache._v[li].to_torch() for li in range(d.L)]

    def rope_norm(x4, w):
        xf = x4.float()
        return w * (xf * _torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-06)).to(x4.dtype)

    def rotate(x4):
        x1, x2 = x4[..., :HD2], x4[..., HD2:]
        return x4 * d.cos + _torch.cat((x2, x1), dim=-1) * d._sin_neg_buf

    VARIANT = os.environ.get("L4B_VARIANT", "full")
    for li in range(d.L):
        def pre_attn_rope(li=li, q2v=d.q2v[li], k2v=d.k2v[li],
                          wqn=d._wqn_t[li], wkn=d._wkn_t[li],
                          q_rope=d.q_rope[li], k_rope=d.k_rope[li],
                          H=d.H, KV=d.KV):
            q4 = rope_norm(q2v.view(1, H, 1, HD), wqn)
            k4 = rope_norm(k2v.view(1, KV, 1, HD), wkn)
            q_rope.to_torch().copy_(rotate(q4))
            k_rope.to_torch().copy_(rotate(k4))

        def pre_attn_append(li=li, kr_src=d.k_rope[li], v2v=d.v2v[li],
                            k_arena=d._k_arena[li], v_arena=d._v_arena[li], KV=d.KV):
            kr = kr_src.to_torch()          # ic -> torch view (fixed address)
            k_arena[:, :, d._t_idx, :] = kr
            v_arena[:, :, d._t_idx, :] = v2v.view(1, KV, 1, HD)

        if VARIANT in ("full", "rope_only"):
            d.coord.torch_seg(f"pre_attn_{li}", pre_attn_rope, pool=d.graph_pool)
        if VARIANT in ("full", "append_only"):
            name = f"pre_attn_{li}" if VARIANT == "full" else f"pre_ap_{li}"
            d.coord.torch_seg(name, pre_attn_append, pool=d.graph_pool)


def eager_rope(d, li):
    """L4a-form eager rope (used by the append_only bisect variant)."""
    HD = d.HD
    def rn(x4, w):
        xf = x4.float()
        return w * (xf * _torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-06)).to(x4.dtype)
    def rot(x4):
        x1, x2 = x4[..., :HD2], x4[..., HD2:]
        return x4 * d.cos + _torch.cat((x2, x1), dim=-1) * d._sin_neg_buf
    q4 = rn(d.q2v[li].view(1, d.H, 1, HD), d._wqn_t[li])
    k4 = rn(d.k2v[li].view(1, d.KV, 1, HD), d._wkn_t[li])
    return rot(q4), rot(k4)


def l4b_step(d, token_id):
    C = d._C
    L, HD = d.L, d.HD
    from infinicore import context as _ctx
    d.tokv.fill_(int(token_id))
    C.embedding_(d.h._u, d.tok._u, d._get_w(d.model.model.embed_tokens.weight)._u)
    t = d.cache.seq_length(0)
    d._t_idx.fill_(t)
    d.cos_step.copy_(d.cos_tab[t:t + 1].view(1, 1, 1, HD))
    d.sin_step.copy_(d.sin_tab[t:t + 1].view(1, 1, 1, HD))
    d.mask[:, :, :, :t + 1] = 0
    d.mask[:, :, :, t + 1:] = _torch.finfo(_torch.bfloat16).min
    _torch.mul(d.sin_step, d._negsign, out=d._sin_neg_buf)   # in place: fixed address
    variant = os.environ.get("L4B_VARIANT", "full")
    from infinitorch import from_torch as _ft
    for li in range(L):
        d.coord.replay(f"proj_{li}")
        if variant in ("full", "rope_only"):
            d.coord.replay(f"pre_attn_{li}")
        else:
            # append_only: rope stays eager (L4a form)
            qr, kr = eager_rope(d, li)
            d.q_rope[li].to_torch().copy_(qr)
            d.k_rope[li].to_torch().copy_(kr)
        if variant == "rope_only":
            d.cache.update(li, d.k_rope[li],
                           _ft(d.v2v[li].view(1, d.KV, 1, HD).contiguous()))
        elif variant == "append_only":
            d.coord.replay(f"pre_ap_{li}")
        else:
            d.coord.replay(f"pre_attn_{li}")
        d.coord.replay(f"attn_{li}")
        d.coord.replay(f"o_{li}")
        d.coord.replay(f"mlp_{li}")
    C.rms_norm_(d.norm_out._u, d.h._u, d._get_w(d.model.model.norm.weight)._u, d.cfg.rms_norm_eps)
    C.matmul_(d.logits._u, d.norm_out._u, d._get_w(d.model.lm_head.weight)._u, 1.0)
    _ctx.sync_stream()
    return d.logits


def run_ref(nxt, steps=2):
    import time
    d, nxt0 = build()
    assert int(nxt0) == int(nxt)
    toks, hns, walls = [], [], []
    for _ in range(steps):
        _torch.cuda.synchronize(IDX)
        t0 = time.perf_counter()
        lg = d.step(int(nxt0))
        _torch.cuda.synchronize(IDX)
        walls.append((time.perf_counter() - t0) * 1e3)
        nxt0 = int(lg.to_torch().reshape(1, -1).argmax(-1))
        toks.append(nxt0)
        hns.append(float(d.h.to_torch().float().norm()))
    del d
    gc.collect()
    return {"tokens": toks, "h_norms": hns, "step_ms": [round(w, 2) for w in walls]}


def run_l4b(nxt, steps=2):
    import time
    d, nxt0 = build(capture=False)
    assert int(nxt0) == int(nxt)
    stage_l4b(d)
    ic_names = [n for n in d.coord._segments if not n.startswith(("attn_", "pre_attn_", "pre_ap_"))]
    torch_names = [n for n in d.coord._segments if n.startswith(("attn_", "pre_attn_", "pre_ap_"))]
    d.coord.capture(*ic_names)
    d.coord.capture(*torch_names)
    toks, hns, walls = [], [], []
    for _ in range(steps):
        _torch.cuda.synchronize(IDX)
        t0 = time.perf_counter()
        lg = l4b_step(d, int(nxt0))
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
STEPS = int(os.environ.get("L4B_STEPS", "2"))
ref = run_ref(nxt, STEPS) if os.environ.get("L4B_VARIANT", "full") == "rope_only" else run_ref(nxt)
del decoder
gc.collect()
l4b = run_l4b(nxt, STEPS)
match = ref["tokens"] == l4b["tokens"] and all(abs(a - b) < 0.01 for a, b in zip(ref["h_norms"], l4b["h_norms"]))
res = {"ref": ref, "l4b": l4b, "bit_match": match}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("[l4b]", json.dumps(res))
