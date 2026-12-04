#!/usr/bin/env python3
"""infinicore-side loader micro-benchmark: cost of the exact per-tensor sequence the loader runs
(host infinicore tensor -> H2D -> stream sync) for a pageable (from_torch) vs pinned source, 1 thread then 8 threads on 8 GPUs.
Also the pinned alloc/free cost alone. Run beside anything (tiny memory, no capture).
Usage: CUDA_VISIBLE_DEVICES=0,...,7 $PY t10_ic_h2d_bench.py"""
import sys, time, threading
sys.path.insert(0, "/root/zenghua/qwen3-transfer/worktree/InfiniLM/python")
import torch, infinicore
shape = [192, 4096]
cpu = infinicore.device("cpu")
t_page = torch.randint(-127, 128, shape, dtype=torch.int8)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100

def bench(label, fn, n=N):
    fn(); infinicore.sync_device(); t0 = time.perf_counter()
    for _ in range(n): fn()
    infinicore.sync_device(); dt = (time.perf_counter() - t0) / n * 1e3
    return dt

def run(tag, idx):
    dev = infinicore.device(f"mars:{idx}"); infinicore.set_device(dev)
    r = {}
    r["pin_alloc+free"] = bench("", lambda: infinicore.empty(shape, dtype=infinicore.int8, device=cpu, pin_memory=True))
    def pageable():
        s = infinicore.from_torch(t_page); s.to(dev); infinicore.sync_stream()
    r["pageable:H2D+sync"] = bench("", pageable)
    src_ic = infinicore.from_torch(t_page)
    def pinned():
        s = infinicore.empty(shape, dtype=infinicore.int8, device=cpu, pin_memory=True); s.copy_(src_ic); s.to(dev); infinicore.sync_stream()
    r["pinned:alloc+copy+H2D+sync"] = bench("", pinned)
    print(f"[{tag}] " + " | ".join(f"{k}: {v:.3f} ms" for k, v in r.items()), flush=True)

run("single gpu0", 0)
ts = [threading.Thread(target=run, args=(f"8thr gpu{i}", i)) for i in range(8)]
[t.start() for t in ts]; [t.join() for t in ts]
