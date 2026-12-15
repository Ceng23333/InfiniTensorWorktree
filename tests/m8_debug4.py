#!/usr/bin/env python
"""M8 debug 4 — static shim model vs native HF: first diverging layer.

Runs the shim STATIC model layer-by-layer and compares per-layer hidden
states against transformers HF (eager, bf16) output_hidden_states.
"""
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

    # ---- shim static, layer by layer
    m = ms.model
    h = m.embed_tokens(x)
    import infinitorch as it
    per_layer = [("embed", h.to_torch().clone())]
    residual = None
    for li, layer in enumerate(m.layers):
        h, residual = layer(pos, h, residual)
        per_layer.append((f"L{li}.attn+mlp", h.to_torch().clone()))
    h_final = m.norm(h)
    logits = ms.compute_logits(h_final)
    shim_logits = logits.to_torch().clone()

    # ---- native HF
    import transformers
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-0.6B"),
        torch_dtype=_torch.bfloat16).cuda(0).eval()
    hf.config._attn_implementation = "eager"
    with _torch.no_grad():
        out = hf(input_ids=_torch.tensor([ids]).cuda(0),
                 output_hidden_states=True)
    hf_states = [s[0].detach() for s in out.hidden_states]   # 29 entries
    hf_logits = out.logits[0, -1].detach()

    print(f"[dbg4] layers: shim {len(per_layer)} hf {len(hf_states)}")
    for i, (tag, hs) in enumerate(per_layer):
        ref = hf_states[i] if i < len(hf_states) else None
        if ref is None:
            continue
        hf_s = ref.transpose(0, 1) if ref.shape[0] == 1 and hs.shape[0] != 1 else ref
        if hf_s.shape != hs.shape:
            print(f"[dbg4] {tag}: shape shim {tuple(hs.shape)} hf {tuple(ref.shape)}")
            continue
        eq = bool(_torch.equal(hs, hf_s))
        md = float((hs.float() - hf_s.float()).abs().max())
        finite = bool(hs.isfinite().all())
        print(f"[dbg4] {tag}: equal {eq} max {md:.4e} finite {finite} "
              f"shim[0,:3] {hs[0,:3].tolist()} hf[0,:3] {hf_s[0,:3].tolist()}")

    sm = shim_logits[-1] if shim_logits.ndim == 2 else shim_logits[:, -1, :]
    sm = sm[0] if sm.ndim == 2 else sm
    top_s = sm.topk(5)
    top_h = hf_logits.topk(5)
    print(f"[dbg4] shim top5 {top_s.indices.tolist()} "
          f"hf top5 {top_h.indices.tolist()}")
    print(f"[dbg4] shim vals {[round(v,2) for v in top_s.values.tolist()]} "
          f"hf vals {[round(v,2) for v in top_h.values.tolist()]}")


if __name__ == "__main__":
    main()
