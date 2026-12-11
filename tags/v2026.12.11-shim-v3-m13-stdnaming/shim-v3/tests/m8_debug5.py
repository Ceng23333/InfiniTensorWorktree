#!/usr/bin/env python
"""M8 debug 5 — layer-0 seam comparison shim vs HF (attn out, mlp out)."""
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


def main():
    from m8_vllm_paged import build_all
    from infinitorch import from_torch
    mp, ms, svc, tok, cfg, engine = build_all(os.environ.get(
        "M8_MODEL", "/private/zenghua/Qwen3-0.6B"))
    from infinitorch.services.foreign_stream import foreign_stream_attach
    foreign_stream_attach()

    ids = tok(PROMPT)["input_ids"]
    T = len(ids)
    x = from_torch(_torch.tensor(ids, dtype=_torch.int64).to(DEV))
    pos = from_torch(_torch.arange(T, dtype=_torch.int64, device=DEV))

    # ---- shim: capture layer-0 internal seams
    l0 = ms.model.layers[0]
    seams = {}

    orig_attn_fwd = l0.self_attn.forward

    def attn_fwd(positions, hidden_states):
        out = orig_attn_fwd(positions, hidden_states)
        seams["attn_out"] = out.to_torch().clone()
        return out
    l0.self_attn.forward = attn_fwd

    orig_mlp_fwd = l0.mlp.forward

    def mlp_fwd(hs):
        out = orig_mlp_fwd(hs)
        seams["mlp_out"] = out.to_torch().clone()
        return out
    l0.mlp.forward = mlp_fwd

    orig_ln = l0.input_layernorm.forward

    def ln_fwd(hs, residual=None):
        out = orig_ln(hs, residual)
        seams["ln1_out"] = (out[0] if isinstance(out, tuple) else out).to_torch().clone()
        return out
    l0.input_layernorm.forward = ln_fwd

    h = ms.model.embed_tokens(x)
    h0, _ = l0(pos, h, None)
    seams["layer_out"] = h0.to_torch().clone()

    # ---- HF: capture the same seams
    import transformers
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-0.6B"),
        torch_dtype=_torch.bfloat16).cuda(0).eval()
    hf.config._attn_implementation = "eager"
    hf_l0 = hf.model.layers[0]
    hf_seams = {}

    def hf_hook(name):
        def hook(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            hf_seams[name] = t.detach().clone()
        return hook
    hf_l0.input_layernorm.register_forward_hook(hf_hook("ln1_out"))
    hf_l0.self_attn.register_forward_hook(hf_hook("attn_out"))
    hf_l0.mlp.register_forward_hook(hf_hook("mlp_out"))
    with _torch.no_grad():
        hf(input_ids=_torch.tensor([ids]).cuda(0))

    for name in ("ln1_out", "attn_out", "mlp_out", "layer_out"):
        a = seams.get(name)
        b = hf_seams.get(name)
        if a is None or b is None:
            print(f"[dbg5] {name}: MISSING shim {a is None} hf {b is None}")
            continue
        if b.shape[0] == 1 and a.shape[0] != 1:
            b = b[0]
        print(f"[dbg5] {name}: equal {bool(_torch.equal(a, b))} "
              f"max {float((a.float()-b.float()).abs().max()):.4e} "
              f"shim[0,:3] {a[0,:3].tolist()} hf[0,:3] {b[0,:3].tolist()} "
              f"shapes {tuple(a.shape)} vs {tuple(b.shape)}")

    # also: shim mlp on the HF attn-out seam (cross-check the mlp math alone)
    if "attn_out" in hf_seams and "attn_out" in seams:
        hs_in = hf_seams["attn_out"][0] if hf_seams["attn_out"].shape[0] == 1 \
            else hf_seams["attn_out"]
        mlp_on_hf = l0.mlp(from_torch(hs_in.contiguous().clone()))
        mv = mlp_on_hf.to_torch()
        ref = hf_seams["mlp_out"][0] if hf_seams["mlp_out"].shape[0] == 1 \
            else hf_seams["mlp_out"]
        print(f"[dbg5] shim-mlp(hf-attn-out) vs hf-mlp-out: "
              f"max {float((mv.float()-ref.float()).abs().max()):.4e}")


if __name__ == "__main__":
    main()
