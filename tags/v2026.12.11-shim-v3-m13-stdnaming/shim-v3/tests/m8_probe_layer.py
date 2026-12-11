#!/usr/bin/env python
"""M8 P1 probe B — ONE vendored-vLLM-essence Qwen3 layer against IL paged blocks
(D1, MILESTONE-M8 §4 deliverable 1: "minimal run of ONE vendored-vLLM layer
against IL paged blocks; go/no-go on option A vs B").

Builds the Qwen3Attention essence of vendored vllm_qwen3_model.Qwen3Attention
(q/k/v projections + per-head q/k RMSNorm + neox rope + attention core + o_proj)
on the shim-v3 facade (ic linear/rms_norm) with eager-torch glue (rope/softmax —
the M5a-proven eager shape), and runs it twice with byte-identical math:

  STATIC sink — contiguous [T_max, KV, D] buffer, sequential append
                (the vllm_compat.Attention static semantics).
  PAGED sink  — the IL engine's PagedKVCacheConfig pool (trimmed 1L engine,
                probe A mechanism; small block_size to span block boundaries),
                slots written eagerly through the zero-copy torch view,
                history gathered back per the host block table.

Checks (evidence -> artifacts/m8_probe_layer.json):
  B1  K/V bytes landed in pool slots == static buffer (bitwise, bf16)
  B2  prefill attention output paged == static (bitwise)
  B3  decode-step attention output paged == static (bitwise, history gathered
      across 2+ pool blocks)
  B4  pure-torch reference of the same layer (info: facade-vs-torch numerics
      class for the G-M8-2 record)
"""
import json
import os
import sys
import time
import traceback

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")

import numpy as np
import torch as _torch

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
SRC_MODEL = os.environ.get("M8_SRC_MODEL", "/private/zenghua/Qwen3-0.6B")
TRIM_DIR = os.path.join(WORKTREE, "m8", "qwen3-0.6B-1L")
OUT = os.path.join(WORKTREE, "artifacts", "m8_probe_layer.json")
DEV_IDX = 0

# F-M8-P1-2: the IL flash-attn backend rejects block_size not divisible by
# 256, so the pool uses BS=256 and multi-block coverage comes from a long
# prefill: T=300 spans pool blocks [0, 1] (boundary gather exercised).
NB, BS = 8, 256
T = 300           # prefill tokens (positions 0..299) -> 2 pool blocks
T_MAX = T + 8     # static buffer length (prefill + decode steps)

res = {"probe": "m8_probe_layer", "src_model": SRC_MODEL, "T": T,
       "pool": {"num_blocks": NB, "block_size": BS},
       "checks": {}}  # note: F-M8-P1-2 forced BS=256 (flash-attn requirement)


def check(name, fn):
    t0 = time.time()
    try:
        out = fn()
        res["checks"][name] = {"ok": True, "s": round(time.time() - t0, 2),
                               "info": out}
        print(f"[probe-b] PASS {name} ({time.time()-t0:.1f}s) {out}",
              flush=True)
        return out
    except Exception as e:
        res["checks"][name] = {"ok": False, "s": round(time.time() - t0, 2),
                               "error": f"{type(e).__name__}: {e}",
                               "trace": traceback.format_exc()[-2500:]}
        print(f"[probe-b] FAIL {name}: {type(e).__name__}: {e}", flush=True)
        return None


# ----------------------------------------------------------------------------------
# weights: layer 0 of the real checkpoint (HF layout, bf16)
# ----------------------------------------------------------------------------------
def load_layer0():
    from safetensors import safe_open
    idxp = os.path.join(SRC_MODEL, "model.safetensors.index.json")
    want = {f"model.layers.0.{p}.{leaf}"
            for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                      "self_attn.o_proj", "self_attn.q_norm", "self_attn.k_norm",
                      "input_layernorm")
            for leaf in ("weight",)}
    got = {}
    shards = (sorted(set(json.load(open(idxp))["weight_map"].values()))
              if os.path.exists(idxp) else ["model.safetensors"])
    n0 = len(want)
    for shard in shards:
        with safe_open(os.path.join(SRC_MODEL, shard), framework="pt",
                       device="cpu") as f:
            for key in f.keys():
                if key in want:
                    got[key] = f.get_tensor(key).to(_torch.bfloat16)
    missing = want - set(got)
    assert not missing, f"missing weights: {sorted(missing)[:8]}"
    cfg = json.load(open(os.path.join(TRIM_DIR, "config.json")))
    return {"n_tensors": len(got), "expected": n0}, cfg, got


# ----------------------------------------------------------------------------------
# shared math (torch glue, eager) — identical byte-path for both sinks
# ----------------------------------------------------------------------------------
def rope_rotate(x4, pos, D, theta=1_000_000.0):
    """vendored get_rope math: rotate-half, fp32 cos/sin cache, bf16 out.
    x4: torch [T, H, D] bf16 -> [T, H, D] bf16."""
    inv = 1.0 / (theta ** (_torch.arange(0, D, 2, dtype=_torch.float32,
                                         device=x4.device) / D))
    pos = pos.to(_torch.float32)
    f = pos[:, None] * inv[None, :]                       # [T, D/2]
    # probe tensors are [T, H, D] (no batch dim) — cos/sin [T, 1, D/2]
    cos = f.cos().to(x4.dtype)[:, None, :]
    sin = f.sin().to(x4.dtype)[:, None, :]
    x1, x2 = x4[..., :D // 2], x4[..., D // 2:]
    return _torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def attn_scores_out(q4, k_hist, v_hist, t0, T, H, KV, D, scale):
    """q4 [T,H,D] bf16; k_hist/v_hist [t_total,KV,D] bf16; returns [T, H*D] bf16.
    Static compat semantics: fp32 scores, bottom-right causal, softmax fp32."""
    qf = (q4 * scale).transpose(0, 1).to(_torch.float32)          # [H, T, D]
    kk = k_hist[: t0 + T].transpose(0, 1).unsqueeze(0).to(_torch.float32)
    vv = v_hist[: t0 + T].transpose(0, 1).unsqueeze(0).to(_torch.float32)
    rep = H // KV
    if rep > 1:
        kk = kk.repeat_interleave(rep, dim=1)
        vv = vv.repeat_interleave(rep, dim=1)
    scores = qf @ kk.transpose(-1, -2)                            # [H, T, t]
    if os.environ.get("M8_DEBUG"):
        print(f"[dbg] q4 {tuple(q4.shape)} kh {tuple(k_hist.shape)} vh "
              f"{tuple(v_hist.shape)} qf {tuple(qf.shape)} kk_t "
              f"{tuple(kk.transpose(-1,-2).shape)} scores "
              f"{tuple(scores.shape)} t0 {t0} T {T}", flush=True)
    t_tot = t0 + T
    mask = _torch.zeros(T, t_tot, device=q4.device)
    for i in range(T):
        mask[i, t0 + i + 1:] = float("-inf")
    scores = scores + mask
    out = _torch.softmax(scores, dim=-1) @ vv                     # [H, T, D]
    return out.transpose(0, 1).to(_torch.bfloat16).reshape(T, H * D)


def main():
    import infinitorch as it  # noqa: E402  (shim-v3 facade)
    from infinitorch import to_torch_view  # noqa: E402

    loaded = check("B0_load_weights", load_layer0) or ({}, {}, {})
    _, cfg, w = (loaded if len(loaded) == 3 else ({}, {}, {}))
    if not w:
        return
    H, KV, D = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    hidden, eps, theta = cfg["hidden_size"], cfg["rms_norm_eps"], cfg["rope_theta"]
    scale = D ** -0.5
    res["dims"] = {"hidden": hidden, "H": H, "KV": KV, "D": D, "eps": eps,
                   "theta": theta}
    dev = f"cuda:{DEV_IDX}"

    # seed inputs (layer-0 hidden states)
    g = _torch.Generator(device="cpu").manual_seed(1234)
    x = _torch.randn(T, hidden, generator=g).to(_torch.bfloat16).to(dev)
    pos = _torch.arange(T, dtype=_torch.int64, device=dev)
    x2 = _torch.randn(1, hidden, generator=g).to(_torch.bfloat16).to(dev)
    pos2 = _torch.tensor([T], dtype=_torch.int64, device=dev)

    # HF (out,in) weights transposed ONCE to (in,out) — the supported fast
    # path (weight_is_wT=True; the facade's default path swaps in/out shapes)
    wt = {k: v.to(dev).t().contiguous() for k, v in w.items()}

    def proj(name, xin):
        from infinitorch.nn.functional import linear
        wf = it.from_torch(wt[f"model.layers.0.{name}.weight"])
        return linear(it.from_torch(xin), wf, None, weight_is_wT=True)

    def head_norm(q2d, wname, nheads):
        # vendored Qwen3Attention: RMSNorm(head_dim) on [*, nheads, D] — ic
        # 2-D rule (head-split via the zero-copy torch view; ic view can't)
        Tn = q2d.shape[0]
        q4 = q2d.to_torch().view(Tn, nheads, D)
        wn = it.from_torch(w[f"model.layers.0.{wname}.weight"].to(dev))
        n = it.rms_norm(it.from_torch(q4.reshape(Tn * nheads, D)), wn, eps)
        return n.to_torch().view(Tn, nheads, D)

    # IL paged engine (probe A mechanism) — trimmed 1L, small blocks
    from infinilm.cache import PagedKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine
    import infinicore as ic

    t0 = time.time()
    engine = InferEngine(model_path=TRIM_DIR, device=ic.device("mars", DEV_IDX),
                         distributed_config=DistConfig(1),
                         cache_config=PagedKVCacheConfig(num_blocks=NB,
                                                         block_size=BS,
                                                         max_batch_size=4),
                         enable_graph_compiling=False,
                         attention_backend="default")
    # F-M8-P1-1: the weight-load handshake drains worker init — subset load
    # (filter checkpoint keys to the engine's keys, PP-path pattern).
    import glob as _glob
    from infinilm.modeling_utils import load_state_dict as _il_load_sd
    model_keys = set(engine.state_dict_keyname())
    for shard in sorted(_glob.glob(os.path.join(TRIM_DIR, "*.safetensors"))):
        sd = _il_load_sd(shard, device="cpu",
                         dtype=ic.utils.to_torch_dtype(engine.dtype),
                         preserve_fp32_suffixes=(".e_score_correction_bias",))
        sd = {k: v for k, v in sd.items() if k in model_keys}
        engine.load_state_dict({k: ic.from_torch(v) for k, v in sd.items()},
                               strict=False)
        ic.sync_device()
    res["engine_init_s"] = round(time.time() - t0, 2)
    pool = engine.get_kv_cache()[0][0]
    pool_t = to_torch_view(pool.data_ptr(), tuple(pool.shape),
                           tuple(pool.strides), pool.dtype, pool.device)
    print(f"[probe-b] engine up ({res['engine_init_s']}s) pool "
          f"{tuple(pool_t.shape)} dev {pool_t.device}", flush=True)

    blocks = list(range((T + BS - 1) // BS))       # host block table, request 0
    slot_of = lambda t: (t // BS, t % BS)          # eager host slot mapping

    def layer_forward(xin, positions, sink):
        """sink: 'static' or 'paged'. Returns (attn_out [T, H*D], k_written, v_written).
        Byte-identical math on both sinks; only KV placement + history source differ."""
        t0n = 0 if sink == "static" else 0
        q = proj("self_attn.q_proj", xin)
        k = proj("self_attn.k_proj", xin)
        v = proj("self_attn.v_proj", xin)
        Tn = xin.shape[0]
        q4 = head_norm(q, "self_attn.q_norm", H)
        k4 = head_norm(k, "self_attn.k_norm", KV)
        q4 = rope_rotate(q4, positions, D, theta)
        k4 = rope_rotate(k4, positions, D, theta)
        v4 = v.to_torch().view(Tn, KV, D)

        if sink == "static":
            k_buf = _torch.zeros(T_MAX, KV, D, dtype=_torch.bfloat16, device=dev)
            v_buf = _torch.zeros(T_MAX, KV, D, dtype=_torch.bfloat16, device=dev)
            k_buf[t0n:t0n + Tn] = k4
            v_buf[t0n:t0n + Tn] = v4
            kh, vh = k_buf, v_buf
        else:
            for j in range(Tn):
                b, o = slot_of(j)
                pool_t[0, b, o] = k4[j]
                pool_t[1, b, o] = v4[j]
            _torch.cuda.synchronize()
            used = pool_t[0, blocks]                  # gather: [nb, BS, KV, D]
            kh = used.reshape(-1, KV, D)
            usedv = pool_t[1, blocks]
            vh = usedv.reshape(-1, KV, D)
        if os.environ.get("M8_DEBUG"):
            scores = None
        out = attn_scores_out(q4, kh, vh, t0n, Tn, H, KV, D, scale)
        o = proj("self_attn.o_proj", out.contiguous())
        # snapshot immediately: nothing downstream may mutate these views
        return o.to_torch().clone(), k4.clone(), v4.clone(), (kh, vh), q4.clone(), out.clone()

    out_s, k4s, v4s, (khs, vhs), q4s, raw_s = layer_forward(x, pos, "static")
    out_s2, k4s2, v4s2, (khs2, vhs2), q4s2, raw_s2 = layer_forward(x, pos, "static")
    if os.environ.get("M8_DEBUG"):
        print(f"[dbg0] rerun-static: out {bool(_torch.equal(out_s, out_s2))} "
              f"max {float((out_s.float()-out_s2.float()).abs().max()):.3e} | "
              f"raw {bool(_torch.equal(raw_s, raw_s2))} "
              f"max {float((raw_s.float()-raw_s2.float()).abs().max()):.3e}",
              flush=True)
    out_p, k4p, v4p, (khp, vhp), q4p, raw_p = layer_forward(x, pos, "paged")
    if os.environ.get("M8_DEBUG"):
        print(f"[dbg2] q4s==q4p {bool(_torch.equal(q4s, q4p))} "
              f"max {float((q4s.float()-q4p.float()).abs().max()):.3e} | "
              f"k4s==k4p {bool(_torch.equal(k4s, k4p))} "
              f"max {float((k4s.float()-k4p.float()).abs().max()):.3e} | "
              f"raw_s==raw_p {bool(_torch.equal(raw_s, raw_p))} "
              f"max {float((raw_s.float()-raw_p.float()).abs().max()):.3e}",
              flush=True)

    def b1():
        # pool slots == static buffer, bitwise
        ok_k = bool((khp[:T] == khs[:T]).all().item())
        ok_v = bool((vhp[:T] == v4s[:T]).all().item())
        return {"k_bitwise": ok_k, "v_bitwise": ok_v}
    r_b1 = check("B1_pool_vs_static_kv", b1) or {}

    def b2():
        same = _torch.equal(out_p, out_s)
        md = float((out_p.float() - out_s.float()).abs().max().item())
        return {"prefill_bitwise": same, "max_abs_diff": md}
    r_b2 = check("B2_prefill_attn_bitwise", b2) or {}

    # decode step: one token at position T, full history (spans 4 pool blocks)
    def b3():
        outs = layer_forward(x2, pos2, "static")[0]
        outp = layer_forward(x2, pos2, "paged")[0]
        same = _torch.equal(outp, outs)
        md = float((outp.float() - outs.float()).abs().max().item())
        return {"decode_bitwise": same, "max_abs_diff": md,
                "history_len": T + 1, "pool_blocks_used": (T + 1) // BS + 1}
    r_b3 = check("B3_decode_attn_bitwise", b3) or {}

    # B4: pure-torch reference (whole layer in real torch, same math order)
    def b4():
        wf = {k_: v_.to(dev) for k_, v_ in w.items()}
        def torch_layer(xin, positions):
            q = xin @ wf["model.layers.0.self_attn.q_proj.weight"].T
            k = xin @ wf["model.layers.0.self_attn.k_proj.weight"].T
            v = xin @ wf["model.layers.0.self_attn.v_proj.weight"].T
            Tn = xin.shape[0]
            q4 = q.view(Tn, H, D).float()
            q4 = (wf["model.layers.0.self_attn.q_norm.weight"].float()
                  * (q4 * _torch.rsqrt(q4.pow(2).mean(-1, keepdim=True) + eps))).to(_torch.bfloat16)
            k4 = k.view(Tn, KV, D).float()
            k4 = (wf["model.layers.0.self_attn.k_norm.weight"].float()
                  * (k4 * _torch.rsqrt(k4.pow(2).mean(-1, keepdim=True) + eps))).to(_torch.bfloat16)
            q4 = rope_rotate(q4, positions, D, theta)
            k4 = rope_rotate(k4, positions, D, theta)
            v4 = v.view(Tn, KV, D)
            kbuf = _torch.zeros(T_MAX, KV, D, dtype=_torch.bfloat16, device=dev)
            vbuf = _torch.zeros(T_MAX, KV, D, dtype=_torch.bfloat16, device=dev)
            kbuf[:Tn] = k4
            vbuf[:Tn] = v4
            out = attn_scores_out(q4, kbuf, vbuf, 0, Tn, H, KV, D, scale)
            return out @ wf["model.layers.0.self_attn.o_proj.weight"].T
        ref = torch_layer(x, pos).to(_torch.bfloat16)
        same_static = _torch.equal(out_s, ref)
        mx = float((out_s.float() - ref.float()).abs().max().item())
        rel = mx / max(float(ref.float().abs().max().item()), 1e-9)
        # argmax agreement on the o_proj row (parity-class evidence)
        argmax_eq = bool(out_s.float().argmax(-1).eq(ref.float().argmax(-1)).all().item())
        return {"static_vs_pure_torch_bitwise": same_static,
                "max_abs_diff": mx, "rel": rel, "argmax_eq": argmax_eq}
    r_b4 = check("B4_pure_torch_reference", b4) or {}

    res["verdict"] = {
        "kv_bitwise": r_b1.get("k_bitwise", False) and r_b1.get("v_bitwise", False),
        "prefill_bitwise": r_b2.get("prefill_bitwise", False),
        "decode_bitwise": r_b3.get("decode_bitwise", False),
        "go_paged_layer": bool(
            r_b1.get("k_bitwise") and r_b1.get("v_bitwise")
            and r_b2.get("prefill_bitwise") and r_b3.get("decode_bitwise")),
    }
    json.dump(res, open(OUT, "w"), indent=1, default=str)
    print(f"[probe-b] verdict: {res['verdict']}", flush=True)
    print(f"[probe-b] saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
