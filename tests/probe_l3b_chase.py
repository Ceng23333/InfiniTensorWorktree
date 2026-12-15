"""L3b — refined bisection after probe v1 findings.

v1 results: orig faithful (token 13, h 434.58); v2_full CORRUPTS (token 61898).
Two v1 variants had probe bugs (double rotation / missing replay loop) — fixed
here. Variants:
  ref, orig, v2_full                : anchors (rerun for one clean artifact)
  staging_math_only                 : orig order; rope math reads STAGING copies
                                      (gather per layer after proj; single rotation)
  orderAB_only                      : original math; all proj+rope writes in loop 1,
                                      appends/attn/o/mlp in loop 2 (reorder only)
  v2_sync                           : v2_full + ic stream sync after upfront scatter

Usage: python3 probe_l3b_chase.py <model_dir> <layers> <out.json>
"""
import contextlib
import json
import os
import sys
import gc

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


def rh_t(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return _torch.cat((-x2, x1), dim=-1)


def build():
    from transformers import AutoTokenizer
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
                                    T + 8, it.dtype.bfloat16, f"mars:{IDX}")
    decoder = shim.CapturedStaticDecoder(model, cache, device_index=IDX)
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        out = model.forward(input_ids=from_torch(pids), past_key_values=cache, use_cache=True)
    nxt = int(out.logits.to_torch()[:, -1, :].argmax(-1))
    decoder.capture()
    return decoder, nxt


def diag(d, li):
    return {"attn": float(d.attn_out[li].to_torch().float().norm()),
            "o": float(d.o_out[li].to_torch().float().norm())}


def replica_step(d, token_id, mode):
    C = d._C
    L, H, KV, HD = d.L, d.H, d.KV, d.HD
    from infinicore import context as _ctx
    trace = {"mode": mode, "per_layer": {}}

    d.tokv.fill_(int(token_id))
    C.embedding_(d.h._u, d.tok._u, d._get_w(d.model.model.embed_tokens.weight)._u)
    t = d.cache.seq_length(0)
    d.cos_step.copy_(d.cos_tab[t:t + 1].view(1, 1, 1, HD))
    d.sin_step.copy_(d.sin_tab[t:t + 1].view(1, 1, 1, HD))
    d.mask[:, :, :, :t + 1] = 0
    d.mask[:, :, :, t + 1:] = _torch.finfo(_torch.bfloat16).min

    staged = mode in ("staging_math_only", "v2_full", "v2_sync")
    if staged:
        _qs = _torch.empty(L, H, HD, dtype=_torch.bfloat16, device=d.torch_dev)
        _ks = _torch.empty(L, KV, HD, dtype=_torch.bfloat16, device=d.torch_dev)
        _qr = _torch.empty(L, H, HD, dtype=_torch.bfloat16, device=d.torch_dev)
        _kr = _torch.empty(L, KV, HD, dtype=_torch.bfloat16, device=d.torch_dev)
        wq_s = _torch.stack([l.self_attn.q_norm.weight for l in d.layers]).view(L, 1, 1, 1, HD)
        wkn_s = _torch.stack([l.self_attn.k_norm.weight for l in d.layers]).view(L, 1, 1, 1, HD)
        _qs_v = _qs.view(L, 1, H, 1, HD)
        _ks_v = _ks.view(L, 1, KV, 1, HD)

    def rope_from_src(li):
        if staged:
            return d._rope_rn(_qs_v[li], wq_s[li]), d._rope_rn(_ks_v[li], wkn_s[li])
        wqn = d._get_w(d.layers[li].self_attn.q_norm.weight).to_torch()
        wkn = d._get_w(d.layers[li].self_attn.k_norm.weight).to_torch()
        return (d._rope_rn(d.q2v[li].view(1, H, 1, HD), wqn),
                d._rope_rn(d.k2v[li].view(1, KV, 1, HD), wkn))

    def rotate_write(li, q4, k4):
        d.q_rope[li].to_torch().copy_(q4 * d.cos + rh_t(q4) * d.sin)
        d.k_rope[li].to_torch().copy_(k4 * d.cos + rh_t(k4) * d.sin)

    def append_attn(li):
        d.cache.update(li, d.k_rope[li],
                       from_torch(d.v2v[li].view(1, KV, 1, HD).contiguous()))
        d.coord.replay(f"attn_{li}")

    if mode == "staging_math_only":
        for li in range(L):          # orig order, staging-source math, single rotation
            d.coord.replay(f"proj_{li}")
            _qs[li].copy_(d.q2v[li].view(H, HD))
            _ks[li].copy_(d.k2v[li].view(KV, HD))
            q4, k4 = rope_from_src(li)
            rotate_write(li, q4, k4)
            append_attn(li)
            trace["per_layer"][li] = diag(d, li)
            d.coord.replay(f"o_{li}")
            d.coord.replay(f"mlp_{li}")
    elif mode in ("orig", "orderAB_only"):
        for li in range(L):
            d.coord.replay(f"proj_{li}")
            q4, k4 = rope_from_src(li)
            rotate_write(li, q4, k4)
        if mode == "orderAB_only":
            for li in range(L):
                append_attn(li)
                trace["per_layer"][li] = diag(d, li)
                d.coord.replay(f"o_{li}")
                d.coord.replay(f"mlp_{li}")
        else:
            for li in range(L):      # orig: append/attn/o/mlp inside the same loop
                append_attn(li)
                trace["per_layer"][li] = diag(d, li)
                d.coord.replay(f"o_{li}")
                d.coord.replay(f"mlp_{li}")
    elif mode in ("v2_full", "v2_sync"):
        for li in range(L):
            d.coord.replay(f"proj_{li}")
            _qs[li].copy_(d.q2v[li].view(H, HD))
            _ks[li].copy_(d.k2v[li].view(KV, HD))
        q4s = d._rope_rn(_qs_v, wq_s)
        k4s = d._rope_rn(_ks_v, wkn_s)
        q_rot = q4s * d.cos + rh_t(q4s) * d.sin
        k_rot = k4s * d.cos + rh_t(k4s) * d.sin
        _qr.copy_(q_rot.reshape(L, H, HD))
        _kr.copy_(k_rot.reshape(L, KV, HD))
        for li in range(L):
            d.q_rope[li].to_torch().copy_(_qr[li].view(1, H, 1, HD))
            d.k_rope[li].to_torch().copy_(_kr[li].view(1, KV, 1, HD))
        if mode == "v2_sync":
            _ctx.sync_stream()
        for li in range(L):
            append_attn(li)
            trace["per_layer"][li] = diag(d, li)
            d.coord.replay(f"o_{li}")
            d.coord.replay(f"mlp_{li}")

    C.rms_norm_(d.norm_out._u, d.h._u, d._get_w(d.model.model.norm.weight)._u, d.cfg.rms_norm_eps)
    C.matmul_(d.logits._u, d.norm_out._u, d._get_w(d.model.lm_head.weight)._u, 1.0)
    _ctx.sync_stream()
    return d.logits, trace


def run_variant(mode, nxt):
    d, nxt0 = build()
    assert int(nxt0) == int(nxt), f"prefill argmax drifted: {nxt0} != {nxt}"
    if mode == "ref":
        toks, hns = [], []
        for _ in range(2):
            lg = d.step(int(nxt0))
            _torch.cuda.synchronize(IDX)
            nxt0 = int(lg.to_torch().reshape(1, -1).argmax(-1))
            toks.append(nxt0)
            hns.append(float(d.h.to_torch().float().norm()))
        return {"tokens": toks, "h_norms": hns, "final_h_norm": hns[-1]}
    lg, tr = replica_step(d, int(nxt0), mode)
    _torch.cuda.synchronize(IDX)
    tok = int(lg.to_torch().reshape(1, -1).argmax(-1))
    tr["token"] = tok
    tr["final_h_norm"] = float(d.h.to_torch().float().norm())
    tr["per_layer"] = {str(k): v for k, v in list(tr["per_layer"].items())[:4]}
    del d
    gc.collect()
    return tr


decoder, nxt = build()
ref = run_variant("ref", nxt)
del decoder
gc.collect()
print("[l3b] ref:", json.dumps(ref), flush=True)

res = {"model": MODEL_DIR, "layers": LAYERS, "ref": ref, "variants": {}}
for mode in ("orig", "staging_math_only", "orderAB_only", "v2_full", "v2_sync"):
    res["variants"][mode] = run_variant(mode, nxt)
    print(f"[l3b] {mode}:", json.dumps(res["variants"][mode]), flush=True)

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("[l3b] done ->", OUT)
