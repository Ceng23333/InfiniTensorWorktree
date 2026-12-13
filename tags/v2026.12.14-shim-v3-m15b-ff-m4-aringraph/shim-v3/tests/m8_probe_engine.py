#!/usr/bin/env python
"""M8 P1 probe A — IL paged-KV engine tether (D1, MILESTONE-M8 §3 Option A).

Questions this probe answers (evidence -> artifacts/m8_probe_engine.json):

  A1  Can an IL C++ InferEngine be constructed with PagedKVCacheConfig on a
      TRIMMED (1-layer) Qwen3-0.6B config, in the SAME process as the shim-v3
      facade (ic-only execution), without perturbing facade numerics
      (E0-class shared-runtime coupling guard, fixed op stream before/after)?
  A2  Is the engine-owned paged pool exposed to python via get_kv_cache() with
      the canonical FlashAttention layout [2, num_blocks, block_size, kv_heads,
      head_dim], and is it writable/readable from the shim side (zero-copy
      torch view over ic storage), bitwise round-trip?
  A3  Does the pool survive independent read paths (fresh view, ic
      narrow+contiguous, sync) — i.e. it is plain ic-owned device memory the
      vendored model can serve from?

Run:  bash -lc "source env_v3.sh && $PY tests/m8_probe_engine.py"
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
OUT = os.path.join(WORKTREE, "artifacts", "m8_probe_engine.json")
DEV_IDX = 0

res = {"probe": "m8_probe_engine", "src_model": SRC_MODEL, "trim_dir": TRIM_DIR,
       "checks": {}, "errors": []}


def check(name, fn):
    t0 = time.time()
    try:
        out = fn()
        res["checks"][name] = {"ok": True, "s": round(time.time() - t0, 2),
                               "info": out}
        print(f"[probe-a] PASS {name} ({time.time()-t0:.1f}s) {out}", flush=True)
        return out
    except Exception as e:
        res["checks"][name] = {"ok": False, "s": round(time.time() - t0, 2),
                               "error": f"{type(e).__name__}: {e}",
                               "trace": traceback.format_exc()[-2000:]}
        print(f"[probe-a] FAIL {name}: {type(e).__name__}: {e}", flush=True)
        return None


# ----------------------------------------------------------------------------------
# trimmed 1-layer config (the pool donor engine — proves a synthesized config works)
# ----------------------------------------------------------------------------------
def make_trim_dir():
    os.makedirs(TRIM_DIR, exist_ok=True)
    cfg = json.load(open(os.path.join(SRC_MODEL, "config.json")))
    cfg["num_hidden_layers"] = 1
    with open(os.path.join(TRIM_DIR, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    # donor engine must pass the weight-load handshake (vendor build quirk:
    # get_kv_cache before any worker LOAD job never drains init — F-M8-P1-1)
    # so symlink the checkpoint shards into the trim dir for the subset load.
    import glob as _glob
    linked = 0
    for pat in ("*.safetensors", "model.safetensors.index.json",
                "generation_config.json", "tokenizer_config.json",
                "tokenizer.json", "vocab.json", "merges.txt"):
        for p in _glob.glob(os.path.join(SRC_MODEL, pat)):
            dst = os.path.join(TRIM_DIR, os.path.basename(p))
            if not os.path.exists(dst):
                os.symlink(p, dst)
                linked += 1
    return {"hidden": cfg["hidden_size"], "heads": cfg["num_attention_heads"],
            "kv_heads": cfg["num_key_value_heads"], "head_dim": cfg["head_dim"],
            "layers": cfg["num_hidden_layers"], "linked": linked}


# ----------------------------------------------------------------------------------
# E0 guard: fixed op stream over the facade (ic matmul + rms_norm) + torch glue,
# hashed bitwise; re-run after engine construction and after pool writes.
# ----------------------------------------------------------------------------------
_FIXED = {}


def _fixed_inputs():
    if not _FIXED:
        g = _torch.Generator(device="cpu").manual_seed(20261208)
        a = _torch.randn(64, 128, generator=g).to(_torch.bfloat16).cuda(DEV_IDX)
        b = _torch.randn(128, 96, generator=g).to(_torch.bfloat16).cuda(DEV_IDX)
        w = _torch.ones(96, dtype=_torch.bfloat16).cuda(DEV_IDX)
        _FIXED.update(a=a, b=b, w=w)
    return _FIXED


def e0_stream():
    """Deterministic facade stream; returns the byte-hash of every output."""
    import hashlib
    import infinitorch as it
    a, b, w = _fixed_inputs()["a"], _fixed_inputs()["b"], _fixed_inputs()["w"]
    ya = it.from_torch(a)
    yb = it.from_torch(b)
    yw = it.from_torch(w)
    m = it.matmul(ya, yb)                    # ic GEMM (bf16)
    m2 = it.add(m, m)                        # ic add
    n = it.rms_norm(m2.reshape(64, 96), yw)  # ic rms_norm (2-D rows rule)
    # torch-glue elementwise on the SAME bytes via zero-copy view (M5a shape)
    t = n.to_torch().float().sin().to(_torch.bfloat16)

    def _raw(x):
        # bf16 has no numpy dtype — hash the raw storage bytes
        return x.contiguous().view(_torch.uint8).cpu().numpy().tobytes()

    h = hashlib.sha256()
    h.update(_raw(t))
    h.update(_raw(m.to_torch()))
    return h.hexdigest()


def main():
    cfgd = check("A0_trim_config", make_trim_dir) or {}
    if not cfgd:
        return

    # -- facade import + warmup BEFORE the engine exists
    import infinitorch as it  # noqa: E402
    from infinitorch import to_torch_view  # noqa: E402

    h0 = check("A1_e0_baseline", e0_stream)

    # -- IL engine, paged, trimmed config
    from infinilm.cache import PagedKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine
    import infinicore as ic

    NB, BS = 32, 256
    t0 = time.time()
    engine = InferEngine(
        model_path=TRIM_DIR,
        device=ic.device("mars", DEV_IDX),
        distributed_config=DistConfig(1),
        cache_config=PagedKVCacheConfig(num_blocks=NB, block_size=BS,
                                        max_batch_size=4),
        enable_graph_compiling=False,
        attention_backend="default",
    )
    # drain the worker-init handshake: the first LOAD job completes init
    # (F-M8-P1-1). Subset load: engine has 1 layer, checkpoint has 28 —
    # filter checkpoint keys to the engine's keys (the loader PP-path pattern).
    import glob as _glob
    from infinilm.modeling_utils import load_state_dict as _il_load_sd
    model_keys = set(engine.state_dict_keyname())
    n_loaded = 0
    for shard in sorted(_glob.glob(os.path.join(TRIM_DIR, "*.safetensors"))):
        sd = _il_load_sd(shard, device="cpu",
                         dtype=ic.utils.to_torch_dtype(engine.dtype),
                         preserve_fp32_suffixes=(".e_score_correction_bias",))
        sd = {k: v for k, v in sd.items() if k in model_keys}
        engine.load_state_dict({k: ic.from_torch(v) for k, v in sd.items()},
                               strict=False)
        ic.sync_device()
        n_loaded += len(sd)
    res["subset_load_n"] = n_loaded
    res["subset_expected"] = len(model_keys)
    dt = time.time() - t0
    res["engine_init_s"] = round(dt, 2)
    print(f"[probe-a] IL paged engine constructed+subset-loaded ({n_loaded}/"
          f"{len(model_keys)} tensors) in {dt:.1f}s "
          f"(trimmed 1L, paged NB={NB} BS={BS})", flush=True)

    check("A2_e0_after_engine_init", e0_stream)

    # -- pool exposure
    def pool_facts():
        ranks = engine.get_kv_cache()
        out = {"n_ranks": len(ranks)}
        r0 = ranks[0]
        out["n_layers"] = len(r0)
        pool = r0[0]
        out["type"] = type(pool).__module__ + "." + type(pool).__name__
        out["shape"] = list(pool.shape)
        out["strides"] = list(pool.strides)
        out["dtype"] = str(pool.dtype)
        out["device"] = str(pool.device)
        out["data_ptr"] = hex(pool.data_ptr())
        out["numel"] = int(pool.numel())
        return out
    pf = check("A3_pool_exposed", pool_facts) or {}
    res["pool"] = pf

    # -- zero-copy torch view over the ic pool + bitwise round-trip
    def roundtrip():
        pool = engine.get_kv_cache()[0][0]
        # strategy 1: shim zero-copy view (l4b-proven mechanism)
        pt = to_torch_view(pool.data_ptr(), tuple(pool.shape),
                           tuple(pool.strides), pool.dtype, pool.device)
        assert tuple(pt.shape) == tuple(pool.shape), pt.shape
        g = _torch.Generator(device="cpu").manual_seed(7)
        # one slot is [kv_heads, head_dim] = pt.shape[3], pt.shape[4]
        k_pat = _torch.randn(pt.shape[3], pt.shape[4],
                             generator=g).to(_torch.bfloat16)
        v_pat = _torch.randn(pt.shape[3], pt.shape[4],
                             generator=g).to(_torch.bfloat16)
        blk, off = 3, 5
        pt[0, blk, off] = k_pat
        pt[1, blk, off] = v_pat
        _torch.cuda.synchronize()
        # independent view (fresh handle) must see the same bytes
        pt2 = to_torch_view(pool.data_ptr(), tuple(pool.shape),
                            tuple(pool.strides), pool.dtype, pool.device)
        ok_k = bool((pt2[0, blk, off] == k_pat.cuda(DEV_IDX)).all().item())
        ok_v = bool((pt2[1, blk, off] == v_pat.cuda(DEV_IDX)).all().item())
        # strategy 2: ic-side read back through narrow+contiguous
        ok_ic = None
        try:
            sl = pool.narrow(0, 0, 1).narrow(1, blk, 1).narrow(2, off, 1)
            sl = sl.reshape(pt.shape[3], pt.shape[4])
            got = sl.to_numpy() if hasattr(sl, "to_numpy") else None
            if got is not None:
                ok_ic = bool((np.asarray(got) == k_pat.float().cpu().numpy()).all())
        except Exception as e:  # record, don't fail the probe on strategy 2
            res.setdefault("notes", {}).update({"ic_readback_err": str(e)})
        return {"torch_view_write_read": ok_k and ok_v,
                "view_device": str(pt.device),
                "k_bitwise": ok_k, "v_bitwise": ok_v, "ic_narrow_readback": ok_ic,
                "block": blk, "offset": off}
    rt = check("A5_pool_roundtrip", roundtrip) or {}

    check("A6_e0_after_pool_writes", e0_stream)

    # -- block/table facts the block manager will encode (doc evidence)
    def meta_facts():
        cc = engine.get_cache_config()
        return {"cache_config": str(type(cc).__name__),
                "num_blocks": cc.num_blocks(), "block_size": cc.block_size(),
                "max_batch_size": cc.max_batch_size(),
                "slots_total": cc.num_blocks() * cc.block_size()}
    check("A7_cache_config_facts", meta_facts)

    res["verdict"] = {
        "engine_tether": bool(pf.get("shape", [0])[0] == 2 if pf else False),
        "roundtrip_bitwise": rt.get("torch_view_write_read", False),
        "e0_clean": (h0 is not None
                     and res["checks"]["A2_e0_after_engine_init"]["ok"]
                     and res["checks"]["A2_e0_after_engine_init"]["info"] == h0
                     and res["checks"]["A6_e0_after_pool_writes"]["ok"]
                     and res["checks"]["A6_e0_after_pool_writes"]["info"] == h0),
    }
    json.dump(res, open(OUT, "w"), indent=1, default=str)
    print(f"[probe-a] verdict: {res['verdict']}", flush=True)
    print(f"[probe-a] saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
