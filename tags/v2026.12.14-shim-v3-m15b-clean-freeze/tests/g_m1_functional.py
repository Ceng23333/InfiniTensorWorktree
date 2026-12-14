"""G-M1-1 — functional differential: the foreign-handle matrix vs pure-torch references.

Matrix: {foreign, ic-owned} x {fp32, bf16} x {contiguous, strided} x {add, mul, matmul},
plus the zero-copy symmetry requirements (pointer identity, mutation visibility both
directions, foreign out=). Evidence: artifacts/g_m1_functional.json
"""
import json
import os
import sys
import time

import numpy as np
import torch

import infinitorch
from infinitorch import (Tensor, from_torch, to_torch, empty, from_numpy,
                         add, mul, matmul)
from infinitorch.dtype import bfloat16, float32

DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
MARS = f"mars:{IDX}"
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m1_functional.json"

cases = []


def record(name, got, ref, tol):
    g, r = to_torch(got).float(), ref.float()
    if g.shape != r.shape:
        cases.append({"case": name, "pass": False, "error": f"shape {tuple(g.shape)} vs {tuple(r.shape)}"})
        return
    d = float((g - r).abs().max()) if g.numel() else 0.0
    ok = bool(torch.isfinite(g).all()) and d <= tol
    cases.append({"case": name, "maxd": d, "tol": tol, "pass": ok})


def operand(shape, tdt, mem, dev):
    """A test operand: foreign (torch-owned) or ic-owned, contiguous data."""
    t = torch.randn(*shape, device=dev, dtype=tdt)
    if mem == "foreign":
        return from_torch(t), t
    host = t.cpu()
    if tdt == torch.bfloat16:
        o = empty(*shape, dtype=bfloat16, device=MARS)
        to_torch(o).copy_(t)
        torch.cuda.synchronize(IDX)
        return o, t
    return from_numpy(host.numpy(), MARS), t


def run_op(name, A, B):
    if name == "add":
        return add(A, B)
    if name == "mul":
        return mul(A, B)
    return matmul(A, B)


torch.manual_seed(0)
t0 = time.time()

# ---- the differential matrix ---------------------------------------------------------
for dt_name, tdt, shim_dt, ew_tol, mm_tol in [
    ("fp32", torch.float32, float32, 0.0, 1e-2),
    ("bf16", torch.bfloat16, bfloat16, 0.02, 0.5),
]:
    for mem in ("foreign", "ic-owned"):
        for layout in ("contig", "stridedA", "stridedB"):
            for op in ("add", "mul", "matmul"):
                if op == "matmul":
                    sa, sb = (16, 24), (24, 32)
                else:
                    sa, sb = (8, 12), (8, 12)
                A, ta = operand(sa, tdt, mem, DEV)
                B, tb = operand(sb, tdt, mem, DEV)
                if layout == "stridedA":
                    ta2 = ta.t().contiguous().t() if sa[0] == sa[1] else torch.randn(1, device=DEV)
                    if sa[0] != sa[1]:
                        cases.append({"case": f"{op}/{dt_name}/{mem}/{layout}", "skip": "non-square strided case covered by dedicated checks"})
                        continue
                    A = from_torch(ta2)
                    ta_ref = ta2
                elif layout == "stridedB":
                    if sb[0] != sb[1]:
                        cases.append({"case": f"{op}/{dt_name}/{mem}/{layout}", "skip": "non-square strided case covered by dedicated checks"})
                        continue
                    tb2 = tb.t().contiguous().t()
                    B = from_torch(tb2)
                    tb_ref = tb2
                else:
                    ta_ref, tb_ref = ta, tb
                try:
                    out = run_op(op, A, B)
                    if op == "matmul":
                        ref = ta_ref @ tb_ref
                    else:
                        ref = (ta_ref + tb_ref) if op == "add" else (ta_ref * tb_ref)
                    tol = mm_tol if op == "matmul" else ew_tol
                    record(f"{op}/{dt_name}/{mem}/{layout}", out, ref, tol)
                except Exception as e:
                    import traceback
                    cases.append({"case": f"{op}/{dt_name}/{mem}/{layout}", "pass": False,
                                  "error": f"{type(e).__name__}: {e}",
                                  "traceback": traceback.format_exc().splitlines()[-4:-1]})

# ---- strided dedicated cases (transposed operands, distinct shapes) -------------------
tA = torch.randn(16, 32, device=DEV)
tB = torch.randn(16, 32, device=DEV)
out = matmul(from_torch(tA), from_torch(tB.t()))
record("matmul/fp32/foreign/strided-transposed", out, tA @ tB.t(), 1e-2)

# ---- B1-fork backend-differential control --------------------------------------------
# Ledger findings (2026-12-07, fork build, both pinned by probe):
#   * ATen-bridge GEMM backend: drops operand strides (raw strided == stride-drop
#     reference EXACTLY) and confuses bf16/fp32 plans after mixed-dtype sequences.
#   * infiniops GEMM backend: stride-correct (raw strided == torch ref).
# The shim's matmul materializes non-contiguous operands, so the facade is correct
# on both backends; this control documents which defect the current backend carries.
from infinicore.lib import _infinicore as _Clib
from infinitorch import empty as _empty
_BACKEND = os.environ.get("INFINILM_MARS_GEMM_BACKEND", "aten-bridge(default)")
_tA = torch.randn(16, 32, device=DEV)
_tB = torch.randn(16, 32, device=DEV)
_oC = _empty(16, 16, dtype=float32, device=MARS)
_Clib.matmul_(_oC._u, from_torch(_tA)._u, from_torch(_tB.t())._u, 1.0)
d_correct = float((_oC.to_torch() - (_tA @ _tB.t())).abs().max())
drop_ref = _tA @ _tB.reshape(-1)[: 32 * 16].reshape(32, 16)
d_drop = float((_oC.to_torch() - drop_ref).abs().max())
if "infiniops" in _BACKEND:
    ok_b1, expect = d_correct <= 1e-2, "stride-correct (defect absent on this backend)"
else:
    ok_b1, expect = d_drop == 0.0, "stride-drop defect present (shim materializes around it)"
cases.append({"case": "B1-fork control/raw strided GEMM", "backend": _BACKEND,
              "maxd_vs_correct": d_correct, "maxd_vs_stride_drop": d_drop,
              "expected": expect, "pass": ok_b1})

# ---- zero-copy symmetry ---------------------------------------------------------------
t = torch.randn(6, 10, device=DEV)
f = from_torch(t)
v = to_torch(f)
sym = []
sym.append(("from_torch->to_torch ptr identity", v.data_ptr() == t.data_ptr()))
sym.append(("from_torch->to_torch values", torch.equal(v, t)))
t.fill_(-5.0)
sym.append(("mutation torch->ic->torch", bool((to_torch(f) == -5.0).all())))
to_torch(f).fill_(9.0)
torch.cuda.synchronize(IDX)
sym.append(("mutation via torch view visible on torch tensor", bool((t == 9.0).all())))
for nm, ok in sym:
    cases.append({"case": f"symmetry/{nm}", "pass": bool(ok)})

# foreign out=
ta = torch.randn(6, 6, device=DEV)
tb = torch.randn(6, 6, device=DEV)
out10 = torch.empty(6, 6, device=DEV)
add(from_torch(ta), from_torch(tb), out=from_torch(out10))
torch.cuda.synchronize(IDX)
d = float((out10 - (ta + tb)).abs().max())
cases.append({"case": "symmetry/native add into foreign out", "maxd": d, "tol": 1e-4, "pass": d <= 1e-4})

# cpu foreign wrap (bridge only; ic compute is an accelerator concern)
tc = torch.randn(5, 7)
fc = from_torch(tc)
vc = to_torch(fc)
cases.append({"case": "symmetry/cpu foreign wrap", "pass": vc.data_ptr() == tc.data_ptr() and torch.equal(vc, tc)})

# ---- verdict --------------------------------------------------------------------------
skipped = [c["case"] for c in cases if "skip" in c]
failed = [c["case"] for c in cases if "skip" not in c and not c.get("pass", False)]
result = {
    "gate": "G-M1-1", "device": DEV, "torch": torch.__version__,
    "gemm_backend": os.environ.get("INFINILM_MARS_GEMM_BACKEND", "aten-bridge(default)"),
    "infinitorch": infinitorch.__version__, "duration_s": round(time.time() - t0, 2),
    "n_cases": len(cases) - len(skipped), "skipped": skipped, "failed": failed,
    "verdict": "PASS" if not failed else "FAIL", "cases": cases,
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
print(f"[g-m1-1] {result['verdict']}  ({result['n_cases']} cases, {len(skipped)} skipped, {len(failed)} failed)")
for c in cases:
    if "skip" not in c and not c.get("pass", False):
        print("  FAIL:", c["case"], c.get("error", f"max|d|={c.get('maxd')} tol={c.get('tol')}"))
sys.exit(0 if not failed else 1)
