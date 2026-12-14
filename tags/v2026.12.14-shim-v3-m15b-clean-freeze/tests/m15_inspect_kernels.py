"""M15 E2 discovery — inspect the infinicore surface for the mha_kvcache
paged-attention op and print every candidate with its signature."""
import inspect

import infinicore
import infinicore.lib._infinicore as C

keys = ("kvc", "mha", "attn", "paged")
print("infinicore level:", sorted(
    n for n in dir(infinicore) if any(k in n.lower() for k in keys)))
print("_C level:", sorted(
    n for n in dir(C) if any(k in n.lower() for k in keys)))
import pkgutil
print("infinicore submodules:", [m.name for m in pkgutil.iter_modules(infinicore.__path__)])
try:
    import infinicore.ops as ops
    print("ops:", [n for n in dir(ops) if not n.startswith("_")][:80])
except Exception as e:
    print("no infinicore.ops:", repr(e))
for n in sorted(dir(C)):
    if any(k in n.lower() for k in keys):
        obj = getattr(C, n)
        try:
            print("C.", n, inspect.signature(obj))
        except Exception:
            print("C.", n, type(obj))
