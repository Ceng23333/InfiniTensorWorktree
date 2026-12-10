"""G-M1-6 (bonus, non-blocking) — capture retention probe on foreign operands.

M4 de-risk: foreign (torch-owned) operands registered via the context retention
call survive graph recording of a native matmul; recording state is clean after
stop. The full capture coordinator is M4 scope (services.graph).
Evidence: artifacts/g_m1_capture_probe.json
"""
import json
import os
import sys
import time

import torch

from infinitorch import from_torch, empty, matmul
from infinitorch import memory

DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m1_capture_probe.json"

checks = {}
t0 = time.time()
try:
    from infinicore import context as ctx

    A = torch.randn(32, 24, device=DEV)
    B = torch.randn(24, 40, device=DEV)
    fa, fb = from_torch(A), from_torch(B)
    out = empty(32, 40, device=f"mars:{IDX}")

    ctx.retain_external(A.data_ptr(), A.numel() * A.element_size())
    ctx.retain_external(B.data_ptr(), B.numel() * B.element_size())
    checks["retention accepted"] = True

    ctx.start_graph_recording()
    matmul(fa, fb, out=out)
    ctx.stop_graph_recording()
    checks["recorded with foreign operands"] = not ctx.is_graph_recording()

    # eager recompute still correct after the recording round-trip
    A.fill_(2.0)
    B.fill_(3.0)
    torch.cuda.synchronize(IDX)
    out2 = matmul(fa, fb)
    d = float((out2.to_torch() - (A @ B)).abs().max())
    checks["eager after recording correct"] = d <= 1e-2
    checks["eager maxd"] = d
except Exception as e:
    checks["error"] = f"{type(e).__name__}: {str(e)[:200]}"

verdict = "PASS" if all(v is True for k, v in checks.items() if k != "eager maxd") else "FAIL"
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump({"gate": "G-M1-6 (bonus)", "verdict": verdict,
               "duration_s": round(time.time() - t0, 2), "checks": checks}, fh, indent=1)
print(f"[g-m1-6] {verdict}  {checks}")
sys.exit(0)  # bonus: never blocks the milestone
