#!/usr/bin/env python
"""M8 debug 7 — shim MLP / attention vs pure-torch reference, same input."""
import json
import os
import sys

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
import torch as _torch
import torch.nn.functional as _F

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
DEV = "cuda:0"
MODEL_DIR = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-0.6B")
PROMPT = "The capital of France is"


def load_ckpt(want):
    from safetensors import safe_open
    idxp = os.path.join(MODEL_DIR, "model.safetensors.index.json")
    shards = (sorted(set(json.load(open(idxp))["weight_map"].values()))
              if os.path.exists(idxp) else ["model.safetensors"])
    sd = {}
    for shard in shards:
        with safe_open(os.path.join(MODEL_DIR, shard), framework="pt",
                       device="cpu") as f:
            for key in f.keys():
                if key in want:
                    sd[key] = f.get_tensor(key).to(_torch.bfloat16).to(DEV)
    missing = want - set(sd)
    assert not missing, missing
    return sd


def main():
    from m8_vllm_paged import build_all
    from infinitorch import from_torch
    import infinitorch as it
    mp, ms, svc, tok, cfg, engine = build_all(MODEL_DIR)
    from infinitorch.services.foreign_stream import foreign_stream_attach
    foreign_stream_attach()

    ids = tok(PROMPT)["input_ids"]
    T = len(ids)
    l0 = ms.model.layers[0]
    attn = l0.self_attn
    mlp = l0.mlp
    H, KV, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    eps = cfg.rms_norm_eps

    # a deterministic input: use the real ln1 output via a quick embed+ln
    from infinitorch import to_torch
    x = from_torch(_torch.tensor(ids, dtype=_torch.int64).to(DEV))
    h = ms.model.embed_tokens(x)
    h_ln = l0.input_layernorm(h)
    h_t = h_ln.to_torch()                      # torch view (kept: h_ln alive)

    # ---------- MLP test
    sd = load_ckpt({f"model.layers.0.mlp.{p}.weight"
                    for p in ("gate_proj", "up_proj", "down_proj")})
    _F = _torch.nn.functional
    gate = h_t @ sd["model.layers.0.mlp.gate_proj.weight"].t()
    up = h_t @ sd["model.layers.0.mlp.up_proj.weight"].t()
    ref = (_F.silu(gate.float()).to(_torch.bfloat16) * up) @ \
        sd["model.layers.0.mlp.down_proj.weight"].t()
    shim_mlp = mlp(h_ln).to_torch()
    print(f"[dbg7] MLP shim-vs-ref max "
          f"{float((shim_mlp.float()-ref.float()).abs().max()):.4e} "
          f"shim[0,:3] {shim_mlp[0,:3].tolist()} ref[0,:3] {ref[0,:3].tolist()}",
          flush=True)
    # bisect: shim gate/up GEMMs vs torch
    from infinitorch.nn.functional import linear as _lin
    g_shim = mlp.gate_proj(h_ln).to_torch()
    u_shim = mlp.up_proj(h_ln).to_torch()
    print(f"[dbg7] gate shim-vs-torch max "
          f"{float((g_shim.float()-gate.float()).abs().max()):.4e} "
          f"up shim-vs-torch max "
          f"{float((u_shim.float()-up.float()).abs().max()):.4e}", flush=True)
    h_shim = _F.silu(g_shim.float()).to(_torch.bfloat16) * u_shim
    d_ref = h_shim @ sd["model.layers.0.mlp.down_proj.weight"].t()
    d_direct = _lin(from_torch(h_shim.contiguous()),
                    it.from_torch(mlp.down_proj.weight), None, weight_is_wT=True)
    print(f"[dbg7] down torch vs ref max "
          f"{float((d_ref.float()-ref.float()).abs().max()):.4e}; "
          f"down shim-direct vs torch max "
          f"{float((d_direct.to_torch().float()-d_ref.float()).abs().max()):.4e} "
          f"direct[0,:3] {d_direct.to_torch()[0,:3].tolist()} "
          f"torch[0,:3] {d_ref[0,:3].tolist()}", flush=True)
    wmatch = _torch.equal(mlp.down_proj.weight,
                          sd["model.layers.0.mlp.down_proj.weight"].t().contiguous())
    print(f"[dbg7] down weight wT match {wmatch}", flush=True)

    # ---------- attention test
    sda = load_ckpt({f"model.layers.0.self_attn.{p}.weight"
                     for p in ("q_proj", "k_proj", "v_proj", "o_proj",
                               "q_norm", "k_norm")})
    q = h_t @ sda["model.layers.0.self_attn.q_proj.weight"].t()
    k = h_t @ sda["model.layers.0.self_attn.k_proj.weight"].t()
    v = h_t @ sda["model.layers.0.self_attn.v_proj.weight"].t()
    q4 = q.view(T, H, D).float()
    k4 = k.view(T, KV, D).float()
    qn = (sda["model.layers.0.self_attn.q_norm.weight"].float()
          * (q4 * _torch.rsqrt(q4.pow(2).mean(-1, keepdim=True) + eps))).to(_torch.bfloat16)
    kn = (sda["model.layers.0.self_attn.k_norm.weight"].float()
          * (k4 * _torch.rsqrt(k4.pow(2).mean(-1, keepdim=True) + eps))).to(_torch.bfloat16)
    theta = (cfg.rope_parameters or {}).get("rope_theta", 1000000.0)
    inv = 1.0 / (theta ** (_torch.arange(0, D, 2, dtype=_torch.float32,
                                         device=DEV) / D))
    posv = _torch.arange(T, dtype=_torch.int64, device=DEV)
    fr = posv[:, None].to(_torch.float32) * inv[None, :]
    emb = _torch.cat((fr, fr), dim=-1)
    cos = emb.cos()[:, None, :].to(_torch.bfloat16)
    sin = emb.sin()[:, None, :].to(_torch.bfloat16)

    def rope(x4):
        x1, x2 = x4[..., :D // 2], x4[..., D // 2:]
        return x4 * cos + _torch.cat((-x2, x1), dim=-1) * sin

    qr, kr = rope(qn), rope(kn)
    rep = H // KV
    kk = kr.transpose(0, 1).unsqueeze(0).repeat_interleave(rep, dim=1).float()
    vv = v.view(T, KV, D).transpose(0, 1).unsqueeze(0).repeat_interleave(rep, dim=1).float()
    qf = qr.transpose(0, 1).unsqueeze(0).float() * (D ** -0.5)
    scores = qf @ kk.transpose(2, 3)
    minv = _torch.finfo(scores.dtype).min
    msk = _torch.full((T, T), minv, device=DEV, dtype=scores.dtype)
    keep = _torch.arange(T, device=DEV).view(1, -1) <= _torch.arange(T, device=DEV).view(-1, 1)
    scores = scores + msk.masked_fill(keep, 0.0)
    w = _F.softmax(scores, dim=-1, dtype=_torch.float32).to(_torch.bfloat16)
    ref_attn = (w @ vv).transpose(1, 2).reshape(T, H * D)
    ref_out = ref_attn @ sda["model.layers.0.self_attn.o_proj.weight"].t()

    shim_q = attn.q_proj(h_ln)
    shim_k = attn.k_proj(h_ln)
    shim_v = attn.v_proj(h_ln)
    sh = attn(from_torch(_torch.arange(T, dtype=_torch.int64, device=DEV)),
              shim_q, shim_k, shim_v) if False else None
    # vendored call signature: qkv split happens inside the attention module's
    # parent; emulate exactly (norm->rope->core->o) with the shim modules:
    q4s = shim_q.to_torch().view(T, H, D)
    k4s = shim_k.to_torch().view(T, KV, D)
    qns = attn.q_norm(from_torch(q4s.contiguous()))
    kns = attn.k_norm(from_torch(k4s.contiguous()))
    qfs = qns.to_torch().reshape(T, -1)
    kfs = kns.to_torch().reshape(T, -1)
    qrs, krs = attn.rotary_emb(
        from_torch(_torch.arange(T, dtype=_torch.int64, device=DEV)),
        from_torch(qfs), from_torch(kfs))
    core = attn.attn(qrs, krs, shim_v)
    shim_out, _ = attn.o_proj(core)
    shim_out = shim_out.to_torch()

    print(f"[dbg7] ATTN shim-vs-ref max "
          f"{float((shim_out.float()-ref_out.float()).abs().max()):.4e} "
          f"shim[0,:3] {shim_out[0,:3].tolist()} ref[0,:3] {ref_out[0,:3].tolist()}",
          flush=True)
    print(f"[dbg7] shim qn vs ref qn max "
          f"{float((qns.to_torch().float()-qn.float()).abs().max()):.4e} "
          f"shim rope q vs ref rope q max "
          f"{float((qrs.to_torch().float()-qr.reshape(T,-1).float()).abs().max()):.4e}",
          flush=True)


if __name__ == "__main__":
    main()
