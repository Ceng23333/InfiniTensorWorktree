#!/usr/bin/env python
"""M9 P1 harness — F-M8-P1-4 differential matrix (ic linear partial writes).

Fact to reproduce: ic GEMM over foreign buffers partially writes —
nondeterministic column truncation at N>1024 boundaries; the vendored v3
Linear was re-routed to bridge-torch GEMMs (correct, slow).

Matrix:
  - model GEMV/GEMM shapes (0.6B + 8B decode rows) + an N boundary sweep
    256..8192 around the reported failure boundary;
  - T (rows) in {1, 8, 64}; dtypes bf16 + fp32;
  - both weight layouts: default materialized w.t() and weight_is_wT=True;
  - per-column max-abs-err heatmap (column truncation => a contiguous
    high-err column block at the tail);
  - determinism bracket: 100 same-process trials of the identical call
    (fresh ic wrappers each trial, SAME output buffer) compared bitwise.

Variants (hypothesis ladder):
  v0 plain functional.linear (the banned path)
  v1 weight_is_wT=True path
  v2 registered foreign regions (foreign_register_region on x/w/out storage)
  v3 foreign_stream attach before the GEMM, sync after

Reference: fp32 CPU matmul on the same data. rel-err budget: the matmul_
baseline ~3e-3 (bf16), ~1e-5 (fp32). Truncation detector: any column whose
max-abs-err > 10x the median column error AND > 0.5 * max|x@w| scale.

Usage: $PY tests/m9_iclinear_matrix.py [--quick] [--json-out path]
"""
import argparse
import json
import os
import sys
import time
import traceback

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")

import torch as _torch

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, WORKTREE)
OUT_DIR = os.path.join(WORKTREE, "artifacts", "m9")
os.makedirs(OUT_DIR, exist_ok=True)
DEV = os.environ.get("M9_DEV", "cuda:0")


def log(*a):
    print("[m9-lin]", *a, flush=True)


# model-shaped rows: (name, K=in, N=out) — 0.6B decode shapes + 8B + lm_head
ROWS_MODEL = [
    ("q06", 1024, 2048), ("k06", 1024, 1024), ("v06", 1024, 1024),
    ("o06", 2048, 1024), ("gate06", 1024, 3072), ("up06", 1024, 3072),
    ("down06", 3072, 1024), ("lm06", 1024, 151936),
    ("q8b", 4096, 4096), ("k8b", 4096, 1024), ("v8b", 4096, 1024),
    ("o8b", 4096, 4096), ("gate8b", 4096, 12288), ("up8b", 4096, 12288),
    ("down8b", 12288, 4096), ("lm8b", 4096, 151936),
]
# N boundary sweep at K=1024, T=1: N = 256..8192 around the N>1024 report
NS = [256, 512, 768, 1024, 1025, 1088, 1280, 1536, 2048, 3072, 4096, 6144, 8192]


def _ref(x2, w):
    """w is (K, N); ref = x @ w."""
    return (x2.float().cpu() @ w.float().cpu())


def _col_err_profile(out, ref, N):
    """per-column max-abs err + truncation detector."""
    err = (out.float().cpu() - ref).abs()  # (T, N)
    col_max = err.max(dim=0).values        # (N,)
    med = col_max.median().item()
    scale = ref.abs().max().item() * 0.5
    bad = (col_max > max(10.0 * med, 1e-6)) & (col_max > scale)
    n_bad = int(bad.sum().item())
    # truncation signature: bad columns form a contiguous tail block
    tail = False
    if n_bad:
        idx = bad.nonzero().flatten()
        tail = bool((idx == torch.arange(idx[-1] - len(idx) + 1,
                                         idx[-1] + 1)).all()) and \
            idx[-1] >= N - max(4, N // 8)
    return {
        "rel_err_fro": float((err.norm() / ref.norm().clamp_min(1e-9)).item()),
        "col_max_median": float(med),
        "n_bad_cols": n_bad,
        "bad_tail": tail,
        "bad_col_range": [int(bad.nonzero().flatten().min()),
                          int(bad.nonzero().flatten().max())] if n_bad else None,
    }


try:
    import torch as _t2  # noqa: F401  (torch.arange helper)
    torch = _t2
except Exception:
    torch = _torch


def run_variant(x2, gemm_w, out, variant):
    """one ic GEMM call under the given variant; returns out tensor."""
    from infinitorch import from_torch
    from infinitorch.nn import functional as F
    from infinitorch.tensor import matmul
    if variant == "v0":
        matmul(from_torch(x2), gemm_w, out=from_torch(out))
    elif variant == "v1":
        # weight_is_wT semantics: gemm_w is already (in,out) contiguous
        matmul(from_torch(x2), gemm_w, out=from_torch(out))
    elif variant == "v2":
        from infinitorch import memory as mem
        reg = getattr(mem, "foreign_register_region", None)
        if reg is None:
            raise RuntimeError("no foreign_register_region")
        def _reg(t):
            return reg(int(t.data_ptr()), int(t.element_size()) * int(t.numel()),
                       dtype=t.dtype, device=t.device,
                       shape=tuple(t.shape), strides=tuple(t.stride()))
        h_x, h_w, h_o = _reg(x2), _reg(gemm_w), _reg(out)
        try:
            matmul(from_torch(x2), gemm_w, out=from_torch(out))
        finally:
            for h in (h_x, h_w, h_o):
                if h is not None:
                    try:
                        mem.release(h)
                    except Exception:
                        pass
    elif variant == "v3":
        from infinitorch.services import foreign_stream as fs
        attach = getattr(fs, "foreign_stream_attach", None)
        if attach is None:
            raise RuntimeError("no foreign_stream_attach")
        s = attach(from_torch(x2))
        try:
            matmul(from_torch(x2), gemm_w, out=from_torch(out))
        finally:
            sync = getattr(fs, "sync_stream", None)
            if sync is not None:
                sync(s)
    elif variant == "v4":
        # ic-owned output: no out= — the result tensor is allocated by the
        # ic runtime (the F-M8-P1-4 suspect: partial writes into ic-owned
        # memory, not torch-owned buffers)
        r = matmul(from_torch(x2), gemm_w)
        got = r.to_torch()
        out.copy_(got)
        _torch.cuda.synchronize()
        return out
    else:
        raise ValueError(variant)
    _torch.cuda.synchronize()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    rows = ROWS_MODEL if not args.quick else ROWS_MODEL[:4]
    ns = NS if not args.quick else NS[:6]
    res = {"harness": "m9_iclinear_matrix", "backend":
           os.environ["INFINILM_MARS_GEMM_BACKEND"],
           "trials": args.trials, "rows": [], "nsweep": [], "verdict": None}

    log("backend", res["backend"], "trials", args.trials)

    # --- model-shape rows -------------------------------------------------
    for (name, K, N) in rows:
        for dtype in (_torch.bfloat16, _torch.float32):
            for T in (1, 8, 64):
                g = _torch.Generator(device="cpu").manual_seed(
                    hash((name, K, N, T)) % (2**31))
                x2 = _torch.randn(T, K, generator=g).to(dtype).to(DEV)
                wT = _torch.randn(K, N, generator=g).to(dtype).to(DEV)
                wN = wT.t().contiguous().t()  # (K,N) view, materialized path
                out = _torch.empty(T, N, dtype=dtype, device=DEV)
                ref = _ref(x2, wT)
                rec = {"name": name, "K": K, "N": N, "T": T,
                       "dtype": str(dtype).split(".")[-1], "variants": {}}
                for variant in ("v0", "v1", "v2", "v3", "v4"):
                    try:
                        gemm_w = wT if variant == "v1" else wN
                        out.zero_()
                        run_variant(x2, gemm_w, out, variant)
                        prof = _col_err_profile(out, ref, N)
                        # determinism bracket: identical call, same buffer
                        d = True
                        first = out.clone()
                        for _ in range(args.trials if T == 1 else 10):
                            out.zero_()
                            run_variant(x2, gemm_w, out, variant)
                            if not _torch.equal(out, first):
                                d = False
                                break
                        prof["deterministic"] = d
                        rec["variants"][variant] = prof
                    except Exception as e:
                        rec["variants"][variant] = {"error": repr(e)[:200]}
                res["rows"].append(rec)
                bad = {v: (r.get("n_bad_cols"), r.get("deterministic"))
                       for v, r in rec["variants"].items()
                       if isinstance(r, dict)}
                log(f"{name} K={K} N={N} T={T} {rec['dtype']}: {bad}")

    # --- N boundary sweep -------------------------------------------------
    for N in ns:
        K, T = 1024, 1
        dtype = _torch.bfloat16
        g = _torch.Generator(device="cpu").manual_seed(N)
        x2 = _torch.randn(T, K, generator=g).to(dtype).to(DEV)
        wT = _torch.randn(K, N, generator=g).to(dtype).to(DEV)
        out = _torch.empty(T, N, dtype=dtype, device=DEV)
        ref = _ref(x2, wT)
        out.zero_()
        try:
            run_variant(x2, wT.t().contiguous().t(), out, "v0")
            prof = _col_err_profile(out, ref, N)
        except Exception as e:
            prof = {"error": repr(e)[:200]}
        prof["N"] = N
        res["nsweep"].append(prof)
        log("N sweep", N, prof.get("n_bad_cols", prof.get("error")))

    # --- verdict ----------------------------------------------------------
    fails = [r for r in res["rows"]
             if any(isinstance(v, dict) and
                    (v.get("n_bad_cols", 0) > 0 or not v.get("deterministic", True))
                    for v in r["variants"].values())]
    ns_fails = [p for p in res["nsweep"] if p.get("n_bad_cols", 0) > 0]
    res["verdict"] = {
        "rows_total": len(res["rows"]),
        "rows_failing": len(fails),
        "nsweep_failing": len(ns_fails),
        "reproduced_F_M8_P1_4": bool(fails or ns_fails),
    }
    out_path = args.json_out or os.path.join(OUT_DIR, "m9_iclinear_matrix.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    log("VERDICT", json.dumps(res["verdict"]), "->", out_path)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
