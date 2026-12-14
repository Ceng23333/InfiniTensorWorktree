"""F-3 probe 2 — escalate the repro toward the real gate configuration.
Stage 1: ic buffers + ic graph segments (captured + replayed)
Stage 2: + StaticKVCache arena
Stage 3: + a torch-captured segment over the same buffers (hcPytorch graph)
Each stage prints bad-ptr counts observed at exit (measured by the wrapper).
"""
import json
import os
import sys

import torch as real_torch
import torch as _torch

import infinitorch as it
from infinitorch.tensor import empty as ic_empty
from infinitorch.services.foreign_stream import foreign_stream_attach
from infinicore.lib import _infinicore as _C

STAGE = sys.argv[1]
foreign_stream_attach()

bufs = [ic_empty(1, 4096, dtype=it.dtype.bfloat16, device="mars:0") for _ in range(64)]
o = ic_empty(1, 4096, dtype=it.dtype.bfloat16, device="mars:0")

if STAGE >= "1":
    # ic graph segment: capture + replay a small add over the buffers
    from infinitorch.services.graph import GraphCoordinator
    coord = GraphCoordinator()
    def seg_add():
        _C.add_(o._u, bufs[0]._u, bufs[1]._u)
    coord.ic("add_seg", seg_add)
    coord.capture("add_seg")
    for _ in range(5):
        coord.replay("add_seg")

if STAGE >= "2":
    from infinitorch import memory
    cache = memory.StaticKVCache(4, 8, 128, 256, it.dtype.bfloat16, "mars:0")
    k = ic_empty(1, 8, 1, 128, dtype=it.dtype.bfloat16, device="mars:0")
    v = ic_empty(1, 8, 1, 128, dtype=it.dtype.bfloat16, device="mars:0")
    cache.update(0, k, v)
    cache.update(0, k, v)

if STAGE >= "3":
    # torch-captured segment over the same ic buffers (hcPytorch graph)
    g = _torch.cuda.CUDAGraph()
    tv = o.to_torch()
    s = _torch.empty_like(tv)
    tv.copy_(s * 2)  # trivial torch kernels writing the ic view
    with _torch.cuda.graph(g):
        s.fill_(1.0)
        tv.copy_(s)
    for _ in range(5):
        g.replay()

print(f"stage {STAGE} done; exiting normally", flush=True)
