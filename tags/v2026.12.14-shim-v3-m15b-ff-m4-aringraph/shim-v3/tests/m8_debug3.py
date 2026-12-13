#!/usr/bin/env python
"""M8 debug 3 — which stage of the K path diverges? V has no norm/rope:
capture layer-0 attn input, compare torch-ref V against the sink V, and dump
the model's loaded q/k norm weights vs checkpoint."""
import json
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

    store_p, store_s = {}, {}

    def wrap(attn, store):
        orig = attn.forward

        def f(positions, hidden_states):
            store["h"] = hidden_states.to_torch().clone()
            return orig(positions, hidden_states)
        attn.forward = f

    a0p = next(m for p, m in mp.named_modules() if p == "model.layers.0.self_attn")
    a0s = next(m for p, m in ms.named_modules() if p == "model.layers.0.self_attn")
    wrap(a0p, store_p)
    wrap(a0s, store_s)

    svc.register("d3p")
    svc.begin_request("d3p", T)
    mp(input_ids=from_torch(_torch.tensor(ids, dtype=_torch.int64).to(DEV)),
       positions=from_torch(_torch.arange(T, dtype=_torch.int64, device=DEV)))
    svc.commit("d3p", T)
    ms(input_ids=from_torch(_torch.tensor(ids, dtype=_torch.int64).to(DEV)),
       positions=from_torch(_torch.arange(T, dtype=_torch.int64, device=DEV)))

    # checkpoint weights
    from safetensors import safe_open
    idxp = os.path.join(MODEL_DIR, "model.safetensors.index.json")
    shards = (sorted(set(json.load(open(idxp))["weight_map"].values()))
              if os.path.exists(idxp) else ["model.safetensors"])
    sd = {}
    want = {f"model.layers.0.self_attn.{p}.weight"
            for p in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm")}
    for shard in shards:
        with safe_open(os.path.join(MODEL_DIR, shard), framework="pt",
                       device="cpu") as f:
            for key in f.keys():
                if key in want:
                    sd[key] = f.get_tensor(key).to(_torch.bfloat16).to(DEV)

    # model's loaded weights for the same modules
    l0p = next(m for p, m in mp.named_modules() if p == "model.layers.0.self_attn")
    print("[dbg3] model q_norm[:4]", l0p.q_norm.weight[:4].tolist(),
          "ckpt", sd["model.layers.0.self_attn.q_norm.weight"][:4].tolist())
    print("[dbg3] model k_norm[:4]", l0p.k_norm.weight[:4].tolist(),
          "ckpt", sd["model.layers.0.self_attn.k_norm.weight"][:4].tolist())
    wq_match = _torch.equal(l0p.q_proj.weight, sd["model.layers.0.self_attn.q_proj.weight"].t().contiguous())
    wk_match = _torch.equal(l0p.k_proj.weight, sd["model.layers.0.self_attn.k_proj.weight"].t().contiguous())
    print(f"[dbg3] q_proj wT match {wq_match}  k_proj wT match {wk_match}")

    h_p = store_p["h"]
    h_s = store_s["h"]
    print(f"[dbg3] attn input equal paged/static: "
          f"{bool(_torch.equal(h_p, h_s))} h[0,:3] {h_p[0,:3].tolist()}")

    v_ref = h_p @ sd["model.layers.0.self_attn.v_proj.weight"].t()  # [T, KV*D]
    v_ref4 = v_ref.view(T, cfg.num_key_value_heads, cfg.head_dim)
    for tag, model in (("paged", mp), ("static", ms)):
        attn = next(m for p, m in model.named_modules()
                    if p == "model.layers.0.self_attn.attn")
        if hasattr(attn, "k_cache"):
            sink_v = attn.v_cache[:T].clone()
            sink_k = attn.k_cache[:T].clone()
        else:
            pk, pv = svc.layer_views(0)
            table = svc.tables["d3p"]
            print(f"[dbg3] paged table {table} seqlen {svc.seqlen['d3p']} "
                  f"pool base {hex(pk.data_ptr())}")
            import torch as _t2
            nb_used = len(table)
            sink_v = pv[table].reshape(-1, pv.shape[-2], pv.shape[-1])[:T].clone()
            sink_k = pk[table].reshape(-1, pk.shape[-2], pk.shape[-1])[:T].clone()
        # pool-integrity probe: record pool byte range vs shim ic alloc ptrs
        if tag == "paged":
            import infinitorch as _it
            base = int(pk.data_ptr()); nbytes = pk.numel() * 2
            lo, hi = base, base + nbytes
            probes = []
            g = _torch.Generator(device="cpu").manual_seed(99)
            pa = _torch.randn(64, 96, generator=g).to(_torch.bfloat16).to(DEV)
            o = _it.matmul(_it.from_torch(pa), _it.from_torch(pa[:, :96]))
            del o
            for probe in svc.views[0]:
                probes.append(hex(int(probe.data_ptr())))
            print(f"[dbg3] pool range {hex(lo)}..{hex(hi)} views {probes}")
        mv = float((sink_v.float() - v_ref4.float()).abs().max())
        print(f"[dbg3] {tag}: V sink vs torch-ref max {mv:.4e} "
              f"sink[0,0,:3] {sink_v[0,0,:3].tolist()} "
              f"ref[0,0,:3] {v_ref4[0,0,:3].tolist()}")
        # also: k ref WITHOUT norm/rope and with norm only
        k_ref_raw = (h_p @ sd["model.layers.0.self_attn.k_proj.weight"].t()
                     ).view(T, cfg.num_key_value_heads, cfg.head_dim)
        mk = float((sink_k.float() - k_ref_raw.float()).abs().max())
        print(f"[dbg3] {tag}: K sink vs raw-k-ref (no norm/rope) max {mk:.4e} "
              f"raw[0,0,:3] {k_ref_raw[0,0,:3].tolist()}")


if __name__ == "__main__":
    main()
