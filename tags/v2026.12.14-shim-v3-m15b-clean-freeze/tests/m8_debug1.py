#!/usr/bin/env python
"""M8 debug — why do the paged and static model instances diverge at layer 0?

Checks (stdout only):
  D1  weight-tensor equality mp vs ms (embed, l0 q/k/v/o proj, q/k norm, norms)
  D2  same-instance determinism (static run twice; paged run twice)
  D3  embed output mp vs ms
  D4  layer-0 qkv + post-norm + post-rope k4 mp vs ms (manual recompute on the
      shared modules' weights)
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
DEV = f"cuda:{0}"


def main():
    from m8_vllm_paged import build_all, greedy_step
    mp, ms, svc, tok, cfg, engine = build_all(os.environ.get(
        "M8_MODEL", "/private/zenghua/Qwen3-0.6B"))
    ids = tok(PROMPT)["input_ids"]
    from infinitorch.services.foreign_stream import foreign_stream_attach as _fsa
    _fsa()
    ids_t = _torch.tensor(ids, dtype=_torch.int64)

    # ---- D1 weights
    import itertools
    def params(model):
        return {p: t for p, t in
                ((path, None) for path, mod in model.named_modules()
                 for path in [path]) }  # placeholder

    def collect(model, paths_wanted):
        out = {}
        for path, mod in model.named_modules():
            if path in paths_wanted:
                for leaf, t in mod._parameters.items():
                    out[f"{path}.{leaf}"] = t
        return out

    wanted = {"model.embed_tokens", "model.layers.0.self_attn.q_proj",
              "model.layers.0.self_attn.k_proj", "model.layers.0.self_attn.o_proj",
              "model.layers.0.self_attn.q_norm", "model.layers.0.self_attn.k_norm",
              "model.layers.0.input_layernorm", "model.layers.0.mlp.gate_proj",
              "model.norm", "lm_head"}
    wp, ws = collect(mp, wanted), collect(ms, wanted)
    print("== D1 weight equality mp vs ms ==", flush=True)
    for k in sorted(wp):
        eq = bool(_torch.equal(wp[k], ws[k]))
        if not eq:
            print(f"  DIFF {k}: max {float((wp[k].float()-ws[k].float()).abs().max()):.4e}")
    print("  (silence above = all equal)", flush=True)

    # ---- D2 same-instance determinism
    def run(model, svc_, req):
        if svc_ is not None:
            svc_.register(req)
        from infinitorch import from_torch as _ft
        nxt = greedy_step(model, svc_, req, ids_t, 0)
        toks = [int(nxt.argmax(-1))]
        for i in range(3):
            nxt = greedy_step(model, svc_, req,
                              _torch.tensor([toks[-1]], dtype=_torch.int64),
                              len(ids) + len(toks) - 1)
            toks.append(int(nxt.argmax(-1)))
        return toks, nxt

    t1, logits1 = run(ms, None, "d2a")
    t2, logits2 = run(ms, None, "d2b")
    print(f"== D2 static rerun: toks {t1 == t2} logits "
          f"{bool(_torch.equal(logits1, logits2))}", flush=True)
    svc.register("d2p1")
    p1, pl1 = run(mp, svc, "d2p1")
    svc.release("d2p1")
    svc.register("d2p2")
    p2, pl2 = run(mp, svc, "d2p2")
    print(f"== D2 paged rerun: toks {p1 == p2} logits "
          f"{bool(_torch.equal(pl1, pl2))}", flush=True)

    # ---- D3 embed
    from infinitorch import from_torch
    x = from_torch(ids_t.to(DEV))
    ep, es = mp.model.embed_tokens(x), ms.model.embed_tokens(x)
    print(f"== D3 embed equal: {bool(_torch.equal(ep.to_torch(), es.to_torch()))} "
          f"shape {tuple(ep.to_torch().shape)} "
          f"max {float((ep.to_torch().float()-es.to_torch().float()).abs().max()):.4e}",
          flush=True)

    # ---- D4 layer-0 manual recompute per instance
    import infinitorch as it
    import vllm_compat_v3 as vc
    def layer0_trace(model):
        h = ep if model is mp else es
        l0 = model.model.layers[0]
        attn = l0.self_attn
        T = h.to_torch().shape[0]
        q = attn.q_proj(h).to_torch()
        k = attn.k_proj(h).to_torch()
        v = attn.v_proj(h).to_torch()
        q4 = q.view(T, attn.num_heads, attn.head_dim)
        k4 = k.view(T, attn.num_kv_heads, attn.head_dim)
        wn_q = it.from_torch(attn.q_norm.weight)
        qn = it.rms_norm(from_torch(q4.reshape(T * attn.num_heads, attn.head_dim)),
                         wn_q, attn.q_norm.eps).to_torch().reshape(q4.shape)
        kn = it.rms_norm(from_torch(k4.reshape(T * attn.num_kv_heads, attn.head_dim)),
                         it.from_torch(attn.k_norm.weight),
                         attn.k_norm.eps).to_torch().reshape(k4.shape)
        pos = _torch.arange(T, dtype=_torch.int64, device=DEV)
        qr, kr = attn.rotary_emb(from_torch(pos),
                                 from_torch(qn.reshape(T, -1)),
                                 from_torch(kn.reshape(T, -1)))
        return {"q_postnorm": qn, "k_postnorm": kn,
                "q_rope": qr.to_torch(), "k_rope": kr.to_torch(),
                "v": v}

    tp_ = layer0_trace(mp)
    ts_ = layer0_trace(ms)
    print("== D4 layer-0 trace mp vs ms ==", flush=True)
    for key in tp_:
        a, b = tp_[key], ts_[key]
        print(f"  {key}: equal {bool(_torch.equal(a, b))} "
              f"max {float((a.float()-b.float()).abs().max()):.4e} "
              f"finite {bool(a.isfinite().all())}", flush=True)

    # ---- D5 fresh instances: prefill-only sink writes, layer 0 + layer 27
    mp2, ms2, svc2, tok2, cfg2, _ = build_all(os.environ.get(
        "M8_MODEL", "/private/zenghua/Qwen3-0.6B"))
    from infinitorch import from_torch as _ft
    x = _ft(ids_t.to(DEV))
    pos = _ft(_torch.arange(len(ids), dtype=_torch.int64, device=DEV))
    svc2.register("d5p")
    svc2.begin_request("d5p", len(ids))
    hp = mp2(input_ids=x, positions=pos)
    hs = ms2(input_ids=x, positions=pos)
    svc2.commit("d5p", len(ids))
    a0 = next(m for pth, m in mp2.named_modules()
              if pth == "model.layers.0.self_attn.attn")
    b0 = next(m for pth, m in ms2.named_modules()
              if pth == "model.layers.0.self_attn.attn")
    n = len(ids)
    pk, pv = svc2.layer_views(0)
    k_paged = pk[0][:n].clone()
    k_static = b0.k_cache[:n].clone()
    print(f"== D5 fresh-instance layer-0 K: equal "
          f"{bool(_torch.equal(k_paged, k_static))} "
          f"max {float((k_paged.float()-k_static.float()).abs().max()):.4e}",
          flush=True)
    print(f"== D5 hidden after full model: equal "
          f"{bool(_torch.equal(hp.to_torch(), hs.to_torch()))} "
          f"max {float((hp.to_torch().float()-hs.to_torch().float()).abs().max()):.4e} "
          f"finite paged {bool(hp.to_torch().isfinite().all())} "
          f"finite static {bool(hs.to_torch().isfinite().all())}", flush=True)


if __name__ == "__main__":
    main()
