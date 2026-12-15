"""G-M4-2 — coordinator lifecycle: registry, state machine, invalidation, re-capture.

States: IDLE -> WARMUP -> CAPTURE -> READY -> INVALID; invalidate -> re-capture;
cancel-on-error leaves no active recording (A7 caveat); registry bookkeeping.
Evidence: artifacts/g_m4_lifecycle.json
"""
import json
import os
import sys
import time

import torch as real_torch

import infinitorch as it
from infinitorch import from_torch
from infinitorch.tensor import empty
from infinitorch.services.graph import GraphCoordinator, IcSegment, READY, INVALID
from infinicore import context as ctx

DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m4_lifecycle.json"

checks = []
t0 = time.time()


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[g-m4-2] {'OK  ' if ok else 'FAIL'} {name:46s} {detail}")


coord = GraphCoordinator()
xa = it.from_torch(real_torch.randn(1, 5120, device=DEV, dtype=real_torch.bfloat16))
wa = it.from_torch(real_torch.randn(5120, 5120, device=DEV, dtype=real_torch.bfloat16))
out = it.empty(1, 5120, dtype=it.dtype.bfloat16, device=f"mars:{IDX}")


def gemm():
    it.matmul(xa, wa, out=out)  # shim op: auto-retains foreign operands during capture


coord.ic("gemm", gemm)
seg = coord.get("gemm")
check("register + initial state IDLE", seg.state == "IDLE")
seg.capture()
check("capture -> READY", seg.state == READY and coord.states()["gemm"] == READY)
coord.replay("gemm")
ctx.sync_stream()
check("replay on READY", True)

# invalidate -> replay must raise -> re-capture recovers
coord.invalidate("gemm")
try:
    seg.replay()
    raised = False
except RuntimeError:
    raised = True
check("replay on INVALID raises", raised)
seg.capture()
coord.replay("gemm")
ctx.sync_stream()
check("re-capture recovers READY + replays", seg.state == READY)

# capture-time error -> INVALID, recording canceled, runtime unpoisoned
def broken():
    it.matmul(xa, wa, out=out)
    raise ValueError("mid-capture failure")


bad = IcSegment("broken", broken)
try:
    bad.capture()
    ok_err = False
except ValueError:
    ok_err = True
check("capture error surfaces", ok_err and bad.state == INVALID)
check("cancel-on-error: recording inactive", not ctx.is_graph_recording())
a4 = real_torch.randn(4, device=DEV)
b4 = real_torch.randn(4, device=DEV)
o4 = it.add(it.from_torch(a4), it.from_torch(b4))
ctx.sync_stream()
check("runtime unpoisoned after cancel", float(o4.to_torch().sum()) == float((a4 + b4).sum()))

# registry bookkeeping
coord.torch_seg("tseg", lambda: None)
coord.torch_seg("tseg2", lambda: None)
check("registry bookkeeping", set(coord.states()) == {"gemm", "tseg", "tseg2"})
coord.invalidate()
check("invalidate-all", all(s == INVALID for s in coord.states().values()))
coord.capture("gemm", "tseg")
check("selective re-capture", coord.states()["gemm"] == READY and coord.states()["tseg"] == READY)

failed = [c for c in checks if not c["pass"]]
result = {
    "gate": "G-M4-2", "verdict": "PASS" if not failed else "FAIL",
    "duration_s": round(time.time() - t0, 1), "checks": checks,
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
print(f"[g-m4-2] verdict: {result['verdict']}")
sys.exit(0 if not failed else 1)
