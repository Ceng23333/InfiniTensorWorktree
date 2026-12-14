"""M15 WA.0 debug 4 — find the cross-module enum conversion surface:
what does _infinilm expose for Device/Type, and what exactly is the ic
device.type object?"""
import torch  # FIRST: runtime link deps

import infinicore
import infinilm.lib._infinilm as M

print("infinilm surface (ype/evice):",
      sorted(n for n in dir(M) if "ype" in n.lower() or "evice" in n.lower()))
d = infinicore.device("mars", 0)
print("ic device.type  :", type(d.type).__module__, type(d.type).__name__,
      repr(d.type))
print("ic _underlying.type:", type(d._underlying.type).__module__,
      type(d._underlying.type).__name__, repr(d._underlying.type))
try:
    import infinilm.lib._infinicore as MC  # noqa: F401
    print("infinilm bundles its own _infinicore!")
except Exception:
    print("no _infinicore inside infinilm.lib (expected)")
# does the _infinilm-registered Type enum accept a value-based construction?
for name in ("Type", "DeviceType", "Device"):
    obj = getattr(M, name, None)
    if obj is not None:
        print("infinilm.", name, "->", type(obj).__module__,
              type(obj).__name__)
        try:
            print("  members:", [m for m in dir(obj) if m.isupper()][:8])
        except Exception as e:
            print("  members err:", e)
