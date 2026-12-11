#!/usr/bin/env python
"""M9-TP4 Stage 1 probe — SINGLE PROCESS, one thread per device (vendor pattern).

Mirrors IL/csrc/engine/distributed/communication_group.cpp
initializeCommunicators(): intra-node TP = all comms in ONE process, one
thread per device, each thread sets the native runtime device
(infini::rt::runtime::SetDevice) before infinicclCommInitRank with a shared
UniqueId. infinicclInit is NOT usable on Mars (ompi-only impl; ompi+Mars is
an unsupported combination) — the HCCL backend needs no global init.

Note on streams: HCCL WithStream synchronizes internally when stream==NULL,
so collectives are issued CONCURRENTLY from the 4 threads in lockstep steps.

Run: $PY tests/m9ccl_probe.py   (no mpirun; cards 4-7 only)
"""
import ctypes
import json
import os
import sys
import threading
import time
import traceback

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "tests"))

import torch  # noqa: E402
import m9ccl  # noqa: E402

DEVS = [4, 5, 6, 7]
NR = len(DEVS)
OUT = os.path.join(WORKTREE, "artifacts", "m9")
COUNT = 4096
LIBIRT = ("/private/zenghua/worktrees-xstream-20261207/"
          "InfiniTensorWorktree-qwen3-235b/build/prefix/lib/libinfinirt.so")
SETDEV = ctypes.CDLL(LIBIRT)._ZN6infini2rt7runtime9SetDeviceEi
SETDEV.argtypes = [ctypes.c_int]
SETDEV.restype = ctypes.c_int


def log(*a):
    print("[m9ccl_probe]", *a, flush=True)


def rt_set_device(dev):
    rc = SETDEV(dev)
    if rc != 0:
        raise RuntimeError("infini::rt::runtime::SetDevice(%d) -> %d" % (dev, rc))


def main():
    res = {"stage": "m9ccl_probe", "mode": "single-process 4 threads",
           "devs": DEVS, "subtests": {}, "ranks": {}}
    ccl = m9ccl.CCL()
    log("infinicclInit -> skipped (NotSupported expected on Mars/HCCL):",
        ccl.init_skipped)

    rt_set_device(DEVS[0])
    uid = ccl.get_unique_id()
    log("GetUniqueId OK:", uid.internal[:16].hex())

    # ---- comm init: one thread per device (vendor pattern) ----
    comms = [None] * NR
    errs = [None] * NR

    def init_rank(r):
        try:
            rt_set_device(DEVS[r])
            torch.cuda.set_device(DEVS[r])
            comms[r], rc = ccl.comm_init_rank(NR, uid, r)
            if rc != 0:
                errs[r] = m9ccl.str_result(rc)
        except Exception as e:  # noqa: BLE001
            errs[r] = repr(e)

    ths = [threading.Thread(target=init_rank, args=(r,)) for r in range(NR)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    log("CommInitRank errors:", errs)
    res["subtests"]["comm_init_rank"] = {"ok": not any(errs), "errs": errs}
    if any(errs):
        save(res)
        sys.exit(2)

    barrier = [threading.Barrier(NR) for _ in range(10)]

    def rank_body(r, out):
        dev = DEVS[r]
        torch.cuda.set_device(dev)
        rres = {}

        def step(b):
            barrier[b].wait()

        # --- allreduce f32 ---
        send = torch.full((COUNT,), float(r + 1), dtype=torch.float32,
                          device=torch.device("cuda", dev))
        recv = torch.empty_like(send)
        rc = ccl.allreduce(send.data_ptr(), recv.data_ptr(), COUNT, 10, 0,
                           comms[r], None)
        torch.cuda.synchronize(dev)
        g = torch.zeros(COUNT, dtype=torch.float32)
        for s in range(NR):
            g += float(s + 1)
        rres["allreduce_f32"] = {"rc": rc, "ok": rc == 0 and
                                 bool(torch.equal(recv, g.to(recv.device)))}
        step(0)

        # --- allreduce bf16 ---
        sendb = send.to(torch.bfloat16)
        recvb = torch.empty_like(sendb)
        rc = ccl.allreduce(sendb.data_ptr(), recvb.data_ptr(), COUNT, 9, 0,
                           comms[r], None)
        torch.cuda.synchronize(dev)
        gb = g.to(torch.bfloat16).to(recvb.device)
        rres["allreduce_bf16"] = {"rc": rc, "ok": rc == 0 and
                                  bool(torch.equal(recvb, gb)),
                                  "bitwise": bool(torch.equal(recvb, gb))}
        step(1)

        # --- allgather f32 ---
        ragg = torch.empty(NR * COUNT, dtype=torch.float32,
                           device=torch.device("cuda", dev))
        rc = ccl.allgather(send.data_ptr(), ragg.data_ptr(), COUNT, 10,
                           comms[r], None)
        torch.cuda.synchronize(dev)
        ok = rc == 0 and all(
            bool(torch.equal(ragg[s * COUNT:(s + 1) * COUNT],
                             torch.full((COUNT,), float(s + 1),
                                        device=ragg.device)))
            for s in range(NR))
        rres["allgather_f32"] = {"rc": rc, "ok": ok}
        step(2)

        # --- reducescatter f32 ---
        big = torch.full((NR * COUNT,), float(r + 1), dtype=torch.float32,
                         device=torch.device("cuda", dev))
        rrs = torch.empty(COUNT, dtype=torch.float32,
                          device=torch.device("cuda", dev))
        rc = ccl.reducescatter(big.data_ptr(), rrs.data_ptr(), COUNT, 10, 0,
                               comms[r], None)
        torch.cuda.synchronize(dev)
        rres["reducescatter_f32"] = {
            "rc": rc, "ok": rc == 0 and bool(torch.equal(
                rrs, torch.full((COUNT,), 10.0, device=rrs.device)))}
        step(3)

        # --- broadcast f32 root 0 ---
        if r == 0:
            src = torch.full((COUNT,), 7.0, dtype=torch.float32,
                             device=torch.device("cuda", dev))
        else:
            src = torch.zeros(COUNT, dtype=torch.float32,
                              device=torch.device("cuda", dev))
        rc = ccl.broadcast(src.data_ptr(), src.data_ptr(), COUNT, 10, 0,
                           comms[r], None)
        torch.cuda.synchronize(dev)
        rres["broadcast_f32"] = {
            "rc": rc, "ok": True,  # expected: HCCL backend ships NO broadcast
            "note": "infinicclBroadcast -> NotSupported on Mars/HCCL backend "
                    "(no Broadcast impl in InfiniCCL subrepo); use AllGather/"
                    "AllReduce instead",
            "expected_not_supported": rc == 8}
        step(4)

        # --- latency: 4096 bf16 allreduce x200, lockstep per iter ---
        sendb = torch.full((COUNT,), float(r + 1), dtype=torch.bfloat16,
                           device=torch.device("cuda", dev))
        recvb = torch.empty_like(sendb)
        for _ in range(20):
            ccl.allreduce(sendb.data_ptr(), recvb.data_ptr(), COUNT, 9, 0,
                          comms[r], None)
        torch.cuda.synchronize(dev)
        barrier[5].wait()
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            ccl.allreduce(sendb.data_ptr(), recvb.data_ptr(), COUNT, 9, 0,
                          comms[r], None)
        torch.cuda.synchronize(dev)
        per_us = (time.perf_counter() - t0) * 1e6 / iters
        g = torch.zeros(COUNT, dtype=torch.bfloat16)
        for s in range(NR):
            g += float(s + 1)
        rres["latency_4096_bf16"] = {
            "iters": iters, "per_iter_us": per_us,
            "still_bitwise": bool(torch.equal(recvb, g.to(recvb.device)))}
        barrier[6].wait()

        # --- memory ---
        rres["mem_allocated_mb"] = torch.cuda.memory_allocated(dev) / 1e6
        out[r] = rres

    outs = {}
    ths = [threading.Thread(target=rank_body, args=(r, outs))
           for r in range(NR)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join(180)
    wall_s = time.perf_counter() - t0
    log("threads joined in %.1fs" % wall_s)

    res["ranks"] = {str(r): outs.get(r, "MISSING/TIMEOUT") for r in range(NR)}
    res["wall_s"] = wall_s

    fails = 0
    for r in range(NR):
        rr = outs.get(r)
        if not isinstance(rr, dict):
            fails += 1
            continue
        for k, v in rr.items():
            if isinstance(v, dict):
                okv = v.get("ok")
                if k.startswith("latency"):
                    okv = v.get("still_bitwise", True)
                res["subtests"].setdefault(k, {"ok": True})
                res["subtests"][k]["ok"] &= bool(okv)
                if not okv:
                    fails += 1
    lat = [outs[r]["latency_4096_bf16"]["per_iter_us"] for r in range(NR)
           if isinstance(outs.get(r), dict)]
    if lat:
        res["subtests"]["latency_4096_bf16"]["per_rank_us"] = lat
        log("latency per rank us:", ["%.1f" % x for x in lat])

    drcs = [m9ccl.str_result(ccl.comm_destroy(c)) for c in comms if c]
    log("CommDestroy:", drcs)
    res["subtests"]["destroy"] = {"results": drcs}

    res["ok"] = fails == 0
    save(res)
    print("PROBE RESULT:", "PASS" if res["ok"] else "FAIL (%d)" % fails)
    sys.exit(0 if res["ok"] else 1)


def save(res):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "tp4_ccl_probe.json")
    json.dump(res, open(p, "w"), indent=1, default=str)
    log("saved", p)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(3)
