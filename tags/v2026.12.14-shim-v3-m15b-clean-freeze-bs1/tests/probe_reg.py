import os
os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")
import torch
from infinitorch import memory as mem
x = torch.zeros(4, 4, device="cuda:1")
print("has reg:", hasattr(mem, "foreign_register_region"))
try:
    h = mem.foreign_register_region(x, x.element_size() * x.numel())
    print("key:", h)
    mem.release(h)
    print("register/release OK")
except Exception as e:
    print("ERR:", repr(e))
