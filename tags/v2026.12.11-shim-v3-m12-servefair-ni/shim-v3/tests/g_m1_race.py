"""G-M1-2 — ordering on foreign memory without sync pairs.

20 trials per mode of: torch-write -> ic native op (foreign operands) -> torch-read,
compared against pure-torch references; any mismatch = raced. Modes: plain, and with
the M0-proven stream attach (set_aten_stream_to_infinicore) when callable.
Evidence: artifacts/g_m1_race.json
"""
import ctypes
import json
import os
import sys
import time

import torch

from infinitorch import from_torch, add

DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m1_race.json"
N = int(os.environ.get("G_M1_RACE_N", "20"))

modes = {"plain": []}

# attach symbol proven: M0 G-M0-2 (_ZN10infinicore7adaptor29set_aten_stream_to_infinicoreEv)
try:
    lib = ctypes.CDLL("libinfinicore_runtime.so")
    attach = getattr(lib, "_ZN10infinicore7adaptor29set_aten_stream_to_infinicoreEv")
    attach.restype = None
    attach.argtypes = []
    modes["attach"] = [attach]
except Exception as e:
    print(f"[g-m1-2] attach unavailable ({type(e).__name__}: {str(e)[:80]}); plain mode only")

torch.manual_seed(1)
A = torch.randn(64, 64, device=DEV)
B = torch.randn(64, 64, device=DEV)
fa = from_torch(A)
fb = from_torch(B)
ref = None

results = {}
for mode, hooks in modes.items():
    raced = 0
    for i in range(N):
        for h in hooks:
            h()
        va = float(i + 1) / (N + 1)
        A.fill_(va)
        B.fill_(va * 2.0)
        out = add(fa, fb)               # ic kernel on foreign memory, no sync pairs
        got = to_torch_read = out.to_torch()
        ref = va + va * 2.0
        if float((got - ref).abs().max()) > 1e-4:
            raced += 1
    results[mode] = {"trials": N, "raced": raced}
    print(f"[g-m1-2] {mode}: raced {raced}/{N}")

verdict = "PASS" if all(r["raced"] == 0 for r in results.values()) else "FAIL"
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump({"gate": "G-M1-2", "verdict": verdict, "results": results}, fh, indent=1)
print(f"[g-m1-2] verdict: {verdict}")
sys.exit(0 if verdict == "PASS" else 1)
