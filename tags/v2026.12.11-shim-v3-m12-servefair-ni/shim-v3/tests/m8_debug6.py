#!/usr/bin/env python
"""M8 debug 6 — stage-by-stage attention comparison vs HF captured seams."""
import os
import sys

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
import torch as _torch

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
PROMPT = "The capital of France is"
DEV = "cuda:0"
MODEL_DIR = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-0.6B")


def main():
    from m8_vllm_paged import build_all
    from infinitorch import from_torch
    import infinitorch as it
    mp, ms, svc, tok, cfg, engine = build_all(MODEL_DIR)
    from infinitorch.services.foreign_stream import foreign_stream_attach
    foreign_stream_attach()

    ids = tok(PROMPT)["input_ids"]
    T = len(ids)
    x = from_torch(_torch.tensor(ids, dtype=_torch.int64).to(DEV))
    pos = from_torch(_torch.arange(T, dtype=_torch.int64, device=DEV))

    # HF seams: ln1 out, q/k/v proj outs, o_proj in, attn out
    import transformers
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=_torch.bfloat16).cuda(0).eval()
    hf.config._attn_implementation = "eager"
    hf_l0 = hf.model.layers[0]
    hf_seams = {}

    def hf_hook(name):
        def hook(mod, inp, out):
            t = out if isinstance(out, _torch.Tensor) else out[0]
            i0 = inp[0].detach().clone() if len(inp) > 0 and \
                isinstance(inp[0], _torch.Tensor) else None
            hf_seams[name] = (t.detach().clone(), i0)
        return hook
    for name, mod in (("ln1", hf_l0.input_layernorm),
                      ("q", hf_l0.self_attn.q_proj),
                      ("k", hf_l0.self_attn.k_proj),
                      ("v", hf_l0.self_attn.v_proj),
                      ("attn", hf_l0.self_attn),
                      ("o", hf_l0.self_attn.o_proj)):
        mod.register_forward_hook(hf_hook(name))
    with _torch.no_grad():
        hf(input_ids=_torch.tensor([ids]).cuda(0))

    # shim: capture attn internals by re-running with captured ln1 input
    l0 = ms.model.layers[0]
    attn = l0.self_attn
    h_ln = hf_seams["ln1"][0][0]                      # [T, hidden] (bf16)
    H, KV, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

    def shim_stage(name, out_shim, key):
        ref = hf_seams[key][0]
        ref = ref[0] if ref.shape[0] == 1 else ref
        a = out_shim if isinstance(out_shim, _torch.Tensor) else out_shim.to_torch()
        print(f"[dbg6] {name}: max {float((a.float()-ref.float()).abs().max()):.4e} "
              f"equal {bool(_torch.equal(a, ref))} shim[0,:3] {a[0,:3].tolist()} "
              f"hf[0,:3] {ref[0,:3].tolist()}")

    q = attn.q_proj(from_torch(h_ln))
    shim_stage("q_proj", q.to_torch(), "q")
    k = attn.k_proj(from_torch(h_ln))
    shim_stage("k_proj", k.to_torch(), "k")
    v = attn.v_proj(from_torch(h_ln))
    shim_stage("v_proj", v.to_torch(), "v")

    # HF attn-out vs shim full attn on hf q/k/v (feed HF's own qkv through the
    # shim head-split/norm/rope/core/o_proj)
    q_hf = hf_seams["q"][0][0]
    k_hf = hf_seams["k"][0][0]
    v_hf = hf_seams["v"][0][0]
    q4 = q_hf.view(T, H, D)
    k4 = k_hf.view(T, KV, D)
    qn = attn.q_norm(from_torch(q4.contiguous()))
    kn = attn.k_norm(from_torch(k4.contiguous()))
    qf = qn.to_torch().reshape(T, -1)
    kf = kn.to_torch().reshape(T, -1)
    qr, kr = attn.rotary_emb(pos, from_torch(qf), from_torch(kf))
    out = attn.attn(qr, kr, from_torch(v_hf.contiguous()))
    o, _ = attn.o_proj(out)
    shim_stage("attn_out(hf qkv)", o.to_torch(), "attn")

    # and o_proj on HF attn seam input directly
    o_in = hf_seams["o"][1]
    if o_in is not None:
        oo, _ = attn.o_proj(from_torch(o_in[0] if o_in.shape[0] == 1 else o_in))
        shim_stage("o_proj(hf in)", oo.to_torch(), "attn")

    # qk-norm check vs HF: HF has no separate seam for normed q — compare
    # shim rope outputs against a torch recompute of the normed-rope path
    theta = (cfg.rope_parameters or {}).get("rope_theta", 1000000.0)
    inv = 1.0 / (theta ** (_torch.arange(0, D, 2, dtype=_torch.float32,
                                         device=DEV) / D))
    posv = _torch.arange(T, dtype=_torch.int64, device=DEV)
    fr = posv[:, None].to(_torch.float32) * inv[None, :]
    emb = _torch.cat((fr, fr), dim=-1)
    cos = emb.cos()[:, None, :].to(_torch.bfloat16)
    sin = emb.sin()[:, None, :].to(_torch.bfloat16)

    def torch_rope(x4):
        x1, x2 = x4[..., :D // 2], x4[..., D // 2:]
        return x4 * cos + _torch.cat((-x2, x1), dim=-1) * sin

    eps = cfg.rms_norm_eps
    q4f = q4.float()
    qn_ref = (attn.q_norm.weight.float()
              * (q4f * _torch.rsqrt(q4f.pow(2).mean(-1, keepdim=True) + eps)))
    qn_ref = qn_ref.to(_torch.bfloat16)
    qn_ic = qn.to_torch()
    print(f"[dbg6] shim q_norm vs torch-ref: max "
          f"{float((qn_ic.float()-qn_ref.float()).abs().max()):.4e} "
          f"finite {bool(qn_ic.isfinite().all())} "
          f"shim[0,:3] {qn_ic[0,:3].tolist()} ref[0,:3] {qn_ref[0,:3].tolist()} "
          f"shim[1,:3] {qn_ic[1,:3].tolist()} ref[1,:3] {qn_ref[1,:3].tolist()}")
    # recompute the norm in torch on the EXACT ic input bytes
    rows = q4.contiguous().reshape(-1, D)
    torch_norm = (attn.q_norm.weight[None, :].float()
                  * (rows.float() * _torch.rsqrt(rows.float().pow(2).mean(-1, keepdim=True) + eps))).to(_torch.bfloat16)
    print(f"[dbg6] torch-norm(rows) vs torch-ref: max "
          f"{float((torch_norm.float()-qn_ref.reshape(-1, D)).float().abs().max()):.4e}")
    # ic rms_norm called directly on the same rows (shim-level)
    o = it.rms_norm(from_torch(rows), it.from_torch(attn.q_norm.weight), eps)
    o_t = o.to_torch()
    print(f"[dbg6] direct ic rms_norm vs torch-norm: max "
          f"{float((o_t.float()-torch_norm.float()).abs().max()):.4e} "
          f"finite {bool(o_t.isfinite().all())} o[0,:3] {o_t[0,:3].tolist()}")
    print(f"[dbg6] cos[0,:3] {cos[0,0,:3].tolist()} sin[0,:3] {sin[0,0,:3].tolist()}")
    # rope on the SAME bf16 qn input, shim vs torch
    qr2, _ = attn.rotary_emb(pos, from_torch(qn_ic.reshape(T, -1)),
                             from_torch(kn.to_torch().reshape(T, -1)))
    qr2t = qr2.to_torch()
    qr2_ref = torch_rope(qn_ic).reshape(T, -1)
    print(f"[dbg6] shim rope vs torch rope (same qn): max "
          f"{float((qr2t.float()-qr2_ref.float()).abs().max()):.4e} "
          f"shim[0,:3] {qr2t[0,:3].tolist()} ref[0,:3] {qr2_ref[0,:3].tolist()}")
    qr_ref = torch_rope(qn_ref).reshape(T, -1)
    print(f"[dbg6] shim q_rope vs torch-ref: max "
          f"{float((qr.to_torch().float()-qr_ref.float()).abs().max()):.4e}")


if __name__ == "__main__":
    main()
