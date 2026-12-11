"""G-M3-3 — arena registry + strict lifetime.

The ic-owned arena regions are registered per region (2 per layer) with the
owning Tensor as holder; strict-mode use-after-release raises on arena views;
reset+re-append overwrites slots correctly; overflow raises.
Evidence: artifacts/g_m3_arena_lifetime.json
"""
import json
import os
import sys
import time

import torch as real_torch

import infinitorch as it
from infinitorch import from_torch

DEV = os.environ.get("G_M1_DEVICE", "cuda:0")
IDX = int(DEV.split(":")[-1] if ":" in DEV else 0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/g_m3_arena_lifetime.json"

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[g-m3-3] {'OK  ' if ok else 'FAIL'} {name:46s} {detail}")


cfg_layers, KVH, HD, MAXLEN = 2, 2, 32, 16
t0 = time.time()

it.memory.reset()
cache = it.memory.StaticKVCache(cfg_layers, KVH, HD, MAXLEN, it.dtype.float32, f"mars:{IDX}")

# 1 — per-region registration: 2 per layer, holder set, lookup by ptr works
regs = cache.regions()
ok1 = len(regs) == 2 * cfg_layers and all(r.holder is not None for r in regs)
ok1 = ok1 and all(it.memory.lookup(r.data) is r for r in regs)
check("2 regions/layer registered, holder set, lookup by ptr", ok1)

# 2 — strict use-after-release raises on arena views
arena0 = cache._k[0]
view0 = arena0.narrow(2, 0, 4)
it.memory.set_strict(True)
cache.release()
try:
    view0.to_torch()
    raised = False
except RuntimeError:
    raised = True
it.memory.set_strict(False)
check("strict use-after-release raises on arena view", raised)

# 3 — reset + re-append overwrites slots bitwise
cache = it.memory.StaticKVCache(cfg_layers, KVH, HD, MAXLEN, it.dtype.float32, f"mars:{IDX}")
k1 = from_torch(real_torch.randn(1, KVH, 1, HD, device=DEV))
v1 = from_torch(real_torch.randn(1, KVH, 1, HD, device=DEV))
for layer in range(cfg_layers):
    cache.update(layer, k1, v1)
cache.reset()
for layer in range(cfg_layers):
    cache.update(layer, k1, v1)
ok3 = True
for layer in range(cfg_layers):
    kv = cache.k_view(layer, 1).to_torch()
    vv = cache.v_view(layer, 1).to_torch()
    ok3 = ok3 and real_torch.equal(kv, k1.to_torch()) and real_torch.equal(vv, v1.to_torch())
check("reset + re-append overwrites slots bitwise", ok3)

# 4 — overflow raises
try:
    for _ in range(MAXLEN + 1):
        for layer in range(cfg_layers):
            cache.update(layer, k1, v1)
    raised_of = False
except RuntimeError:
    raised_of = True
check("overflow raises RuntimeError", raised_of)

# 5 — stale slots beyond length are never read: views are exact-length
kv = cache.k_view(0).to_torch()
t_len = cache.seq_length(0)
check("views are exact-length (t, not max_len)", tuple(kv.shape) == (1, KVH, min(t_len, MAXLEN), HD),
      f"shape {tuple(kv.shape)}")

cache.release()
it.memory.reset()
failed = [c for c in checks if not c["pass"]]
result = {
    "gate": "G-M3-3", "verdict": "PASS" if not failed else "FAIL",
    "duration_s": round(time.time() - t0, 2), "checks": checks,
}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
print(f"[g-m3-3] verdict: {result['verdict']}")
sys.exit(0 if not failed else 1)
