#!/usr/bin/env python
"""M8 debug 8 — rope comparison vs HF captured cos/sin and normed q/k."""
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
    mp, ms, svc, tok, cfg, engine = build_all(MODEL_DIR)
    from infinitorch.services.foreign_stream import foreign_stream_attach
    foreign_stream_attach()

    ids = tok(PROMPT)["input_ids"]
    T = len(ids)

    import transformers
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=_torch.bfloat16).cuda(0).eval()
    hf.config._attn_implementation = "eager"
    hf_l0 = hf.model.layers[0]
    cap = {}

    def rot_hook(mod, inp, out):
        cos, sin = out
        cap["cos"] = cos.detach().clone()
        cap["sin"] = sin.detach().clone()
        cap["pos"] = inp[0].detach().clone() if len(inp) else None
    hf.model.rotary_emb.register_forward_hook(rot_hook)

    def qn_hook(mod, inp, out):
        cap["qn"] = out.detach().clone()
    def kn_hook(mod, inp, out):
        cap["kn"] = out.detach().clone()
    hf_l0.self_attn.q_norm.register_forward_hook(qn_hook)
    hf_l0.self_attn.k_norm.register_forward_hook(kn_hook)

    with _torch.no_grad():
        hf(input_ids=_torch.tensor([ids]).cuda(0))

    print(f"[dbg8] HF cos shape {tuple(cap['cos'].shape)} sin {tuple(cap['sin'].shape)} "
          f"pos {cap['pos'].flatten().tolist() if cap['pos'] is not None else None}")
    cos = cap["cos"][0]   # [T, 1, D] or [T, D]
    sin = cap["sin"][0]
    print(f"[dbg8] HF cos[1,:6] {cos[1].flatten()[:6].tolist()} "
          f"sin[1,:6] {sin[1].flatten()[:6].tolist()}")

    # shim rope on the HF normed q
    l0 = ms.model.layers[0]
    attn = l0.self_attn
    qn = cap["qn"][0] if cap["qn"].shape[0] == 1 else cap["qn"]   # [T, H, D]
    kn = cap["kn"][0] if cap["kn"].shape[0] == 1 else cap["kn"]
    Tq = qn.shape[0]
    pos = _torch.arange(Tq, dtype=_torch.int64, device=DEV)
    qr, kr = attn.rotary_emb(from_torch(pos),
                             from_torch(qn.reshape(Tq, -1).contiguous()),
                             from_torch(kn.reshape(Tq, -1).contiguous()))
    qr = qr if isinstance(qr, _torch.Tensor) else qr.to_torch()

    # HF applies rope inside attention: recompute HF-side rope from cap
    def hf_rope(x4):
        c = cos.reshape(cos.shape[0], -1)[:, None, :].to(x4.dtype)  # [T,1,D]
        s = sin.reshape(sin.shape[0], -1)[:, None, :].to(x4.dtype)
        x1, x2 = x4[..., : x4.shape[-1] // 2], x4[..., x4.shape[-1] // 2:]
        return x4 * c + _torch.cat((-x2, x1), dim=-1) * s

    q4 = qn.view(Tq, attn.num_heads, attn.head_dim)
    qr_hf = hf_rope(q4)                              # [T, H, D]
    qr_shim4 = qr.reshape(Tq, attn.num_heads, attn.head_dim)
    print(f"[dbg8] shim q_rope vs HF q_rope: max "
          f"{float((qr_shim4.float()-qr_hf.float()).abs().max()):.4e} "
          f"shim[1,:3] {qr_shim4[1,0,:3].tolist()} "
          f"hf[1,:3] {qr_hf[1,0,:3].tolist()}")


if __name__ == "__main__":
    main()
