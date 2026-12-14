#!/usr/bin/env python
"""_m9dist smoke: 4-rank threads-mode AllReduce/AllGather/ReduceScatter
roundtrip via infinicore::op::distributed, bitwise vs torch golden.
Mirrors tests/m9ccl_probe.py (cards 4-7)."""
import os
import sys
import threading
import time

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm", "lib"))
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))

import torch
import _m9dist

DEVS = [4, 5, 6, 7]
NR = 4
COUNT = 4096
DT = "bfloat16"

print("version", _m9dist.__version__, "fp", _m9dist.abi_fingerprint)

import hashlib
lib = os.environ.get("M9_CCL_LIB")
if not lib:
    lib = ("/private/zenghua/worktrees-xstream-20261207/"
           "InfiniTensorWorktree-qwen3-235b/build/prefix/lib/libinfiniccl.so")
fp_real = hashlib.md5(open(lib, "rb").read()).hexdigest()
assert fp_real == _m9dist.abi_fingerprint, "ABI fingerprint drift!"

from m9_tp4_model import LIBIRT  # rt setdevice helper (ctypes, pre-CCL only)
import ctypes
SETDEV = ctypes.CDLL(LIBIRT)._ZN6infini2rt7runtime9SetDeviceEi
SETDEV.argtypes = [ctypes.c_int]

comms = [None] * NR
errs = [None] * NR
uid = _m9dist.get_unique_id(DEVS[0])
log = lambda *a: print("[m9dist_smoke]", *a, flush=True)


def init_rank(r):
    try:
        SETDEV(DEVS[r])
        torch.cuda.set_device(DEVS[r])
        comms[r] = _m9dist.comm_init_rank(NR, uid, r, DEVS[r])
    except Exception as e:
        errs[r] = repr(e)


ths = [threading.Thread(target=init_rank, args=(r,)) for r in range(NR)]
for t in ths:
    t.start()
for t in ths:
    t.join()
log("comm init errors:", errs)
assert not any(errs)

results = {}
b = threading.Barrier(NR)
# F-M9-18: infinicore current-device state is process-global; serialize the
# device-select + op-launch region (kernels remain async per-device streams)
LOCK = threading.Lock()


def ic_op(dev, fn):
    with LOCK:
        _m9dist.warm_device(dev)
        fn()


def rank_body(r):
    try:
        _body(r)
    except Exception as e:
        print("rank", r, "EXC", repr(e)[:200], flush=True)


def _body(r):
    dev = DEVS[r]
    torch.cuda.set_device(dev)
    b.wait()
    td = torch.bfloat16
    ok = {}
    # allreduce
    send = torch.full((COUNT,), float(r + 1), dtype=td,
                      device=torch.device("cuda", dev))
    out = torch.empty_like(send)
    torch.cuda.synchronize(dev)
    ic_op(dev, lambda: _m9dist.allreduce_into(
        out.data_ptr(), send.data_ptr(), [COUNT], DT, comms[r], "sum", dev))
    torch.cuda.synchronize(dev)
    g = torch.zeros(COUNT, dtype=td)
    for s in range(NR):
        g += float(s + 1)
    ok["allreduce_bf16_bitwise"] = bool(torch.equal(out, g.to(out.device)))
    # allgather
    agg = torch.empty(NR * COUNT, dtype=td, device=out.device)
    torch.cuda.synchronize(dev)
    ic_op(dev, lambda: _m9dist.allgather_into(
        agg.data_ptr(), send.data_ptr(), [COUNT], DT, comms[r], dev))
    torch.cuda.synchronize(dev)
    okag = all(bool(torch.equal(agg[s * COUNT:(s + 1) * COUNT],
                                torch.full((COUNT,), float(s + 1),
                                           device=agg.device)))
               for s in range(NR))
    ok["allgather_bitwise"] = okag
    # reduce_scatter
    big = torch.full((NR * COUNT,), float(r + 1), dtype=td,
                     device=torch.device("cuda", dev))
    rs = torch.empty(COUNT, dtype=td, device=out.device)
    torch.cuda.synchronize(dev)
    ic_op(dev, lambda: _m9dist.reduce_scatter_into(
        rs.data_ptr(), big.data_ptr(), [NR * COUNT], [COUNT], DT,
        comms[r], "sum", dev))
    torch.cuda.synchronize(dev)
    ok["reduce_scatter_bitwise"] = bool(torch.equal(
        rs, torch.full((COUNT,), 10.0, device=rs.device)))
    # latency
    for _ in range(20):
        ic_op(dev, lambda: _m9dist.allreduce_into(
            out.data_ptr(), send.data_ptr(), [COUNT], DT, comms[r], "sum",
            dev))
    torch.cuda.synchronize(dev)
    b.wait()
    t0 = time.perf_counter()
    for _ in range(200):
        ic_op(dev, lambda: _m9dist.allreduce_into(
            out.data_ptr(), send.data_ptr(), [COUNT], DT, comms[r], "sum",
            dev))
    torch.cuda.synchronize(dev)
    us = (time.perf_counter() - t0) * 1e6 / 200
    ok["lat_us"] = us
    b.wait()
    results[r] = ok


ths = [threading.Thread(target=rank_body, args=(r,)) for r in range(NR)]
for t in ths:
    t.start()
for t in ths:
    t.join(180)

allok = True
for r in range(NR):
    rr = results.get(r)
    if not rr:
        allok = False
        print("rank", r, "MISSING")
        continue
    for k, v in rr.items():
        if k == "lat_us":
            continue
        allok &= bool(v)
    print("rank", r, rr)
for r in range(NR):
    _m9dist.comm_destroy(comms[r])
print("M9DIST SMOKE:", "PASS" if allok else "FAIL")
sys.exit(0 if allok else 1)
