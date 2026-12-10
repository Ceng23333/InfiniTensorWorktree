#!/usr/bin/env python
"""M8 debug 9 — full vendored layer on HF seams + MLP weight verification."""
import json
import os
import sys

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
import torch as _torch

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
DEV = "cuda:0"
MODEL_DIR = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-0.6B")
PROMPT = "The capital of France is"


def main():
    from m8_vllm_paged import build_all
    from infinitorch import from_torch
    mp, ms, svc, tok, cfg, engine = build_all(MODEL_DIR)
    from infinitorch.services.foreign_stream import foreign_stream_attach
    foreign_stream_attach()

    ids = tok(PROMPT)["input_ids"]
    T = len(ids)

    # HF captures
    import transformers
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=_torch.bfloat16).cuda(0).eval()
    hf.config._attn_implementation = "eager"
    hf_l0 = hf.model.layers[0]
    cap = {}

    def hook(name):
        def f(mod, inp, out):
            t = out if isinstance(out, _torch.Tensor) else out[0]
            cap[name] = t.detach().clone()
        return f
    hf_l0.register_forward_hook(hook("layer_out"))
    hf_l0.input_layernorm.register_forward_hook(hook("ln1"))
    with _torch.no_grad():
        hf(input_ids=_torch.tensor([ids]).cuda(0))
    embed_h = cap["ln1"].detach().clone()  # not embed; but we need residual:
    # residual for layer 0 = the raw embed output — capture via embed hook
    def embed_hook(mod, inp, out):
        cap["embed"] = out.detach().clone()
    hf.model.embed_tokens.register_forward_hook(embed_hook)
    with _torch.no_grad():
        hf(input_ids=_torch.tensor([ids]).cuda(0))

    residual = cap["embed"][0]           # [T, hidden] raw embed
    h_ln = cap["ln1"][0] if cap["ln1"].shape[0] == 1 else cap["ln1"]

    # run the vendored layer on HF seams (attention gets h_ln)
    l0 = ms.model.layers[0]
    h = from_torch(h_ln.contiguous())
    attn_out = l0.self_attn(positions=from_torch(
        _torch.arange(T, dtype=_torch.int64, device=DEV)), hidden_states=h)
    attn_out_t = attn_out.to_torch()
    hf_attn = None
    def attn_hook(mod, inp, out):
        nonlocal hf_attn
        hf_attn = (out[0] if isinstance(out, tuple) else out).detach().clone()
    hf_l0.self_attn.register_forward_hook(attn_hook)
    with _torch.no_grad():
        hf(input_ids=_torch.tensor([ids]).cuda(0))
    print(f"[dbg9] attn_out shim-vs-hf (on hf ln1): max "
          f"{float((attn_out_t.float()-hf_attn[0].float()).abs().max()):.4e} "
          f"row0 eq {bool(_torch.equal(attn_out_t[0], hf_attn[0]))}", flush=True)

    # residual add + ln2 + mlp + residual add — full layer output
    import infinitorch.nn.functional as _lf
    hidden = from_torch(attn_out_t + residual)
    hidden2, res2 = l0.post_attention_layernorm(hidden)
    mlp_out = l0.mlp(hidden2)
    layer_out = from_torch(res2.to_torch() + mlp_out.to_torch())
    hf_layer_out = cap["layer_out"][0] if cap["layer_out"].shape[0] == 1 \
        else cap["layer_out"]
    print(f"[dbg9] full layer shim-vs-hf: max "
          f"{float((layer_out.to_torch().float()-hf_layer_out.float()).abs().max()):.4e} "
          f"row0 eq {bool(_torch.equal(layer_out.to_torch()[0], hf_layer_out))}",
          flush=True)

    # mlp weights vs checkpoint
    from safetensors import safe_open
    want = {f"model.layers.0.mlp.{p}.weight"
            for p in ("gate_proj", "up_proj", "down_proj")}
    got = {}
    idxp = os.path.join(MODEL_DIR, "model.safetensors.index.json")
    shards = (sorted(set(json.load(open(idxp))["weight_map"].values()))
              if os.path.exists(idxp) else ["model.safetensors"])
    for shard in shards:
        with safe_open(os.path.join(MODEL_DIR, shard), framework="pt",
                       device="cpu") as f:
            for key in f.keys():
                if key in want:
                    got[key] = f.get_tensor(key).to(_torch.bfloat16).to(DEV)
    for name in ("gate_proj", "up_proj", "down_proj"):
        w = getattr(l0.mlp, name).weight
        ok = bool(_torch.equal(w, got[f"model.layers.0.mlp.{name}.weight"]))
        print(f"[dbg9] mlp {name} weight match ckpt: {ok}", flush=True)


if __name__ == "__main__":
    main()
