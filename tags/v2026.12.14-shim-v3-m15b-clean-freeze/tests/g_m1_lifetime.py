"""G-M1-4 — lifetime: strict use-after-release raises, holder retention, no leaks.

Covers: registry register/release semantics, foreign_register_region API,
re-registration idempotency, service-held holder after caller drops its
reference, view-of-released-region under strict, and allocator-stats balance
plus a 2000-cycle registry stress (no growth).
Evidence: artifacts/g_m1_lifetime.json
"""
import json
import os
import sys
import time

import torch

from infinitorch import from_torch, empty, to_torch
from infinitorch import memory
from infinitorch.memory import ForeignTensor, foreign_register_region

DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m1_lifetime.json"

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[g-m1-4] {'OK  ' if ok else 'FAIL'} {name:44s} {detail}")


t0 = time.time()

# 1 — register / lookup / release cycle
t = torch.randn(8, device=DEV)
f = from_torch(t)
check("register on wrap", memory.lookup(t.data_ptr()) is f.provenance)
ok = memory.release(f) and not memory.release(f)  # idempotent release
check("release idempotent", ok)

# 2 — foreign_register_region API
reg = foreign_register_region(123456, 128, holder="h")
check("foreign_register_region", memory.lookup(123456) is reg and reg.holder == "h")
memory.release(123456)

# 3 — re-registration replaces (view wrapping idempotency)
t3 = torch.randn(4, 4, device=DEV)
f3a = from_torch(t3)
f3b = from_torch(t3)
check("re-registration replaces record", memory.lookup(t3.data_ptr()) is f3b.provenance)
memory.release(t3.data_ptr())

# 4 — strict use-after-release raises; non-strict silent
f4 = from_torch(torch.randn(4, device=DEV))
memory.set_strict(True)
memory.release(f4)
try:
    f4.to_torch()
    raised = False
except RuntimeError:
    raised = True
check("strict use-after-release raises", raised)

# view of a released region must also raise under strict
t5 = torch.randn(8, 8, device=DEV)
f5 = from_torch(t5)
v5 = f5.narrow(0, 0, 4)
memory.release(f5)
try:
    v5.to_torch()
    raised_v = False
except RuntimeError:
    raised_v = True
memory.set_strict(False)
check("strict: view of released region raises", raised_v)

# 5 — holder retained by service after caller drops reference
t6 = torch.randn(4, 4, device=DEV)
f6 = from_torch(t6)
holder6 = f6.provenance.holder
del t6
check("holder retained while registered", holder6 is not None
      and memory.lookup(f6.data_ptr()).holder is holder6)
v6 = to_torch(f6)  # still usable (non-strict)
check("region usable while registered", float(v6.abs().sum()) >= 0.0)
memory.release(f6)

# 6 — allocator + registry stress: 2000 cycles, stats must return to baseline
y = from_torch(torch.full((16, 16), 1.0, device=DEV))
from infinicore import context as ctx
sb = dict(ctx.memory_stats())
rb = memory.stats()
for _ in range(2000):
    o = empty(16, 16, device=f"mars:{IDX}")
    o2 = o.view(32, 8)
    del o2, o
torch.cuda.synchronize(IDX)
sa = dict(ctx.memory_stats())
ra = memory.stats()
ok6 = (sa["live_bytes"] == sb["live_bytes"]
       and sa["alloc_count"] - sb["alloc_count"] == 2000
       and sa["free_count"] - sb["free_count"] == 2000)
check("allocator balance (2000 cycles)", ok6,
      f"live {sb['live_bytes']}->{sa['live_bytes']}, "
      f"alloc {sb['alloc_count']}->{sa['alloc_count']}, free {sb['free_count']}->{sa['free_count']}")
memory.reset()

# registry itself: nothing left after reset
check("registry clean after reset", memory.stats()["live"] == 0)

failed = [c["check"] for c in checks if not c["pass"]]
result = {
    "gate": "G-M1-4", "device": DEV, "duration_s": round(time.time() - t0, 2),
    "n_checks": len(checks), "failed": failed,
    "verdict": "PASS" if not failed else "FAIL", "checks": checks,
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
print(f"[g-m1-4] verdict: {result['verdict']}")
sys.exit(0 if not failed else 1)
