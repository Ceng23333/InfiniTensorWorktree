"""F-3 root-cause discrimination probe.

Question: where does the exit-time 'hc_memory bad ptr' storm come from?
A: allocate ic buffers, release them EXPLICITLY, normal exit
B: allocate ic buffers, DON'T release, normal exit (GC/teardown releases)
C: same as B but os._exit(0) (skip interpreter/GC teardown entirely)
D: ic buffer + foreign (torch) handle both alive, normal exit
If A is clean and B storms -> the HC runtime mishandles GC/teardown-ordered
releases (vendor atexit bug). If C is clean too -> purely exit-path ordering.
If A also storms -> something more basic (allocator bookkeeping).
"""
import os
import sys
import subprocess

MODE = sys.argv[1]

import torch as real_torch
import infinitorch as it
from infinitorch.tensor import empty as ic_empty
from infinitorch import from_torch
from infinitorch.services.foreign_stream import foreign_stream_attach

foreign_stream_attach()
bufs = [ic_empty(1, 4096, dtype=it.dtype.bfloat16, device="mars:0") for _ in range(64)]
ft = from_torch(real_torch.zeros(1, 4096, dtype=real_torch.bfloat16, device="cuda"))
if MODE == "A":
    for b in bufs:
        b.release()
elif MODE == "C":
    print("done; os._exit")
    sys.stdout.flush()
    os._exit(0)
print(f"mode {MODE} done, {len(bufs)} ic bufs + 1 foreign alive; exiting normally")
sys.stdout.flush()
