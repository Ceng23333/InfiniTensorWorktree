#!/usr/bin/env python3
"""Loader H2D micro-benchmark (torch = the same hcMemcpyAsync path the InfiniCore loader uses).
Per-call cost of a 786 KiB host->device copy (one expert slice) for pageable vs pinned source, sync-per-copy vs batched;
single GPU, then 8 threads on 8 GPUs (the loader's shape). Needs all 8 GPUs visible and ~1 GB free per GPU.
Usage: $PY t10_h2d_bench.py [--iters 200] [--n 786432]"""
import argparse, threading, time
import torch
p = argparse.ArgumentParser(); p.add_argument("--iters", type=int, default=200); p.add_argument("--n", type=int, default=786 * 1024)
p.add_argument("--threads", type=int, default=8)
a = p.parse_args()
n = a.n

def timed(fn, sync_end, iters):
    for _ in range(5): fn()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(iters): fn()
    if sync_end: torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3

def run(tag, devid):
    torch.cuda.set_device(devid); dev = torch.device(f"cuda:{devid}")
    dst = torch.empty(n, dtype=torch.uint8, device=dev)
    page = torch.empty(n, dtype=torch.uint8); pin = torch.empty(n, dtype=torch.uint8).pin_memory()
    big = torch.empty(n * 64, dtype=torch.uint8, device=dev)
    bpage = torch.empty(n * 64, dtype=torch.uint8); bpin = torch.empty(n * 64, dtype=torch.uint8).pin_memory()
    r = {
        "pageable sync-each": timed(lambda: dst.copy_(page, non_blocking=False), False, a.iters),
        "pageable async-each": timed(lambda: dst.copy_(page, non_blocking=True), True, a.iters),
        "pinned async-each": timed(lambda: dst.copy_(pin, non_blocking=True), True, a.iters),
        "pageable x64 batch": timed(lambda: big.copy_(bpage, non_blocking=True), True, max(8, a.iters // 8)),
        "pinned x64 batch": timed(lambda: big.copy_(bpin, non_blocking=True), True, max(8, a.iters // 8)),
    }
    print(f"[{tag}] " + " | ".join(f"{k}: {v:.3f} ms" for k, v in r.items()) + f"  (per-copy-equivalent for batch: {r['pinned x64 batch']/64*1000:.1f} us)", flush=True)

print(f"dev0={torch.cuda.get_device_name(0)} n={n} bytes iters={a.iters}", flush=True)
run("single gpu0", 0)
ts = [threading.Thread(target=run, args=(f"8thr gpu{i}", i)) for i in range(a.threads)]
[t.start() for t in ts]; [t.join() for t in ts]
