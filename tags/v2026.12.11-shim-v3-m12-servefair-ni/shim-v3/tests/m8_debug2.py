#!/usr/bin/env python
"""M8 debug 2 — per-instance sink consistency test.

For each model instance (static, paged): capture the layer-0 self_attn input
via the Module.__call__ hook, recompute the K path in pure torch from the
captured input (norm -> proj -> head-split -> qk-norm -> rope), then compare
against that instance's sink (static k_cache / pool slots).
"""
import os
import sys

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
import torch as _torch
import torch.nn.functional as _F

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
PROMPT = "The capital of France is"
DEV = "cuda:0"


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return _torch.cat((-x2, x1), dim=-1)


def main():
    from m8_vllm_paged import build_all
    import infinitorch as it
    from infinitorch import from_torch
    from infinitorch.nn import Module

    mp, ms, svc, tok, cfg, engine = build_all(os.environ.get(
        "M8_MODEL", "/private/zenghua/Qwen3-0.6B"))
    from infinitorch.services.foreign_stream import foreign_stream_attach
    foreign_stream_attach()

    ids = tok(PROMPT)["input_ids"]
    T = len(ids)

    captured = {}

    orig_call = Module.__call__

    def capture_call(self, *args, **kwargs):
        pth = None
        for p, m in self._parent_refs.items() if hasattr(self, "_parent_refs") else []:
            pass
        captured.setdefault("last", []).append((self, args))
        return orig_call(self, *args, **kwargs)

    # simpler: wrap the two attn modules' forward directly
    def wrap(attn, store):
        orig = attn.forward

        def f(positions, hidden_states):
            store["in_hidden"] = hidden_states.to_torch().clone()
            store["in_pos"] = positions.to_torch().clone()
            return orig(positions, hidden_states)
        attn.forward = f

    a0p = next(m for p, m in mp.named_modules()
               if p == "model.layers.0.self_attn")
    a0s = next(m for p, m in ms.named_modules()
               if p == "model.layers.0.self_attn")
    store_p, store_s = {}, {}
    wrap(a0p, store_p)
    wrap(a0s, store_s)

    # run each instance
    svc.register("d5p")
    svc.begin_request("d5p", T)
    xp = from_torch(ids and _torch.tensor(ids, dtype=_torch.int64).to(DEV))
    pos = from_torch(_torch.arange(T, dtype=_torch.int64, device=DEV))
    hp = mp(input_ids=xp, positions=pos)
    svc.commit("d5p", T)
    hs = ms(input_ids=from_torch(_torch.tensor(ids, dtype=_torch.int64).to(DEV)),
            positions=pos)

    for tag, store, model, attn in (("paged", store_p, mp, a0p),
                                    ("static", store_s, ms, a0s)):
        h_in = store["in_hidden"]            # [T, hidden] bf16 (post-ln)
        w = {}
        for p, m in model.named_modules():
            w[p] = m
        import json as _json
        from safetensors import safe_open
        # pure-torch recompute from the captured input
        sd = {}
        idxp = os.path.join(os.environ.get("M8_MODEL",
                                           "/private/zenghua/Qwen3-0.6B"),
                            "model.safetensors.index.json")
        shards = (sorted(set(_json.load(open(idxp))["weight_map"].values()))
                  if os.path.exists(idxp) else ["model.safetensors"])
        want = {"model.layers.0.self_attn.q_proj.weight",
                "model.layers.0.self_attn.k_proj.weight",
                "model.layers.0.self_attn.q_norm.weight",
                "model.layers.0.self_attn.k_norm.weight"}
        for shard in shards:
            md = os.environ.get("M8_MODEL", "/private/zenghua/Qwen3-0.6B")
            with safe_open(os.path.join(md, shard), framework="pt",
                           device="cpu") as f:
                for key in f.keys():
                    if key in want:
                        sd[key] = f.get_tensor(key).to(_torch.bfloat16).to(DEV)
        q = h_in @ sd["model.layers.0.self_attn.q_proj.weight"].t()
        k = h_in @ sd["model.layers.0.self_attn.k_proj.weight"].t()
        H, KV, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        q4 = q.view(T, H, D).float()
        k4 = k.view(T, KV, D).float()
        eps = cfg.rms_norm_eps
        qn = (sd["model.layers.0.self_attn.q_norm.weight"].float()
              * (q4 * _torch.rsqrt(q4.pow(2).mean(-1, keepdim=True) + eps)))
        kn = (sd["model.layers.0.self_attn.k_norm.weight"].float()
              * (k4 * _torch.rsqrt(k4.pow(2).mean(-1, keepdim=True) + eps)))
        qn = qn.to(_torch.bfloat16)
        kn = kn.to(_torch.bfloat16)
        theta = (cfg.rope_parameters or {}).get("rope_theta", 1000000.0)
        inv = 1.0 / (theta ** (_torch.arange(0, D, 2, dtype=_torch.float32,
                                             device=DEV) / D))
        posv = _torch.arange(T, dtype=_torch.int64, device=DEV)
        fr = posv[:, None].to(_torch.float32) * inv[None, :]
        emb = _torch.cat((fr, fr), dim=-1)
        cos = emb.cos()[:, None, :].to(_torch.bfloat16)
        sin = emb.sin()[:, None, :].to(_torch.bfloat16)
        k_rope = kn * cos + rotate_half(kn) * sin          # [T, KV, D] bf16

        # sink values
        if hasattr(attn, "k_cache"):
            sink = attn.k_cache[:T].clone()
        else:
            pk, _ = svc.layer_views(0)
            sink = pk[0][:T].clone()
        eq = bool(_torch.equal(sink, k_rope))
        md = float((sink.float() - k_rope.float()).abs().max())
        print(f"[dbg2] {tag}: sink==torch-ref {eq} max {md:.4e} "
              f"sink[0,:3] {sink[0,0,:3].tolist()} ref[0,:3] "
              f"{k_rope[0,0,:3].tolist()}", flush=True)


if __name__ == "__main__":
    main()
