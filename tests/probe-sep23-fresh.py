#!/usr/bin/env python3
"""Phase 0 probe v2: HCCL infiniccl (128-byte uid) inside torch CUDA graph.

Self-contained ctypes bindings per infiniccl.h (sep23 build):
  infinicclUniqueId_t = { char internal[128]; }  (passed BY VALUE to CommInitRank)
Checks eager AR correctness, then in-graph capture/replay freshness.
"""
import ctypes, json, os, sys, threading, traceback

FX = "/fx"
RT = FX + "/m16-rt"
import ctypes
ctypes.CDLL("/fx/ccl-ctn/prefix/lib/ccl_rt_shim.so", mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL("/fx/ccl-ctn/prefix/lib/libinfinirt.so", mode=ctypes.RTLD_GLOBAL)
import torch  # noqa: E402  (pre-load infinirt BEFORE torch below)

# Pre-load matching infinirt (defines infinirtGetDevice) before torch's sdk libs
ctypes.CDLL("/r2b/ccl-hccl/lib/libinfinirt.so", mode=ctypes.RTLD_GLOBAL)

LIB = "/r2b/ccl-hccl/lib/libinfiniccl.so"
lib = ctypes.CDLL(LIB)
lib.infinicclGetUniqueId.argtypes = [ctypes.POINTER(ctypes.c_char * 128)]
lib.infinicclGetUniqueId.restype = ctypes.c_int
lib.infinicclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                      ctypes.c_int, ctypes.c_char * 128,
                                      ctypes.c_int]
lib.infinicclCommInitRank.restype = ctypes.c_int
lib.infinicclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p]
lib.infinicclAllReduce.restype = ctypes.c_int

RTS = ctypes.CDLL("/fx/ccl-ctn/prefix/lib/libinfinirt.so")
rts_set_device = getattr(RTS, "_ZN6infini2rt7runtime9SetDeviceEi")
rts_set_device.argtypes = [ctypes.c_int]
rts_set_device.restype = ctypes.c_int

# dtype ids: check infiniccl.h enum; probe prints, we assert known mapping below
DT_BF16 = None
DEVS = [0, 1]
NR = 2
COUNT = 2048

out = {}
barrier = threading.Barrier(2)
uid_blob = None

def worker(rank, dev):
    global uid_blob
    try:
        rc = rts_set_device(dev)
        assert rc == 0, f"infinirtSetDevice rc={rc}"
        card = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(card)

        if rank == 0:
            uid = (ctypes.c_char * 128)()
            rcu = lib.infinicclGetUniqueId(ctypes.byref(uid))
            assert rcu == 0, f"GetUniqueId rc={rcu}"
            uid_blob = bytes(uid)
            comm = ctypes.c_void_p()
            rc = lib.infinicclCommInitRank(ctypes.byref(comm), NR, uid, 0)
            assert rc == 0, f"CommInitRank rc={rc}"
            barrier.wait()
        else:
            barrier.wait()
            uid = (ctypes.c_char * 128)(*uid_blob)
            comm = ctypes.c_void_p()
            rc = lib.infinicclCommInitRank(ctypes.byref(comm), NR, uid, rank)
            assert rc == 0, f"CommInitRank rc={rc}"
        barrier.wait()

        # dtype probe: find bf16 enum id by trying eager AR against known math
        expected = float(1 + 2)
        found = None
        for dt in range(0, 12):
            t = torch.full((COUNT,), float(rank + 1), dtype=torch.bfloat16, device=card)
            rc = lib.infinicclAllReduce(t.data_ptr(), t.data_ptr(), COUNT,
                                        dt, 0, comm, None)
            torch.cuda.synchronize(card)
            if rc == 0 and bool((t == expected).all()):
                found = dt
                break
        out[f"bf16_dt_r{rank}"] = found
        assert found is not None, "no bf16 dtype id worked"
        dt_bf16 = found

        # capture probe: fill + AR(stream) inside graph; replay must be fresh
        t2 = torch.zeros((COUNT,), dtype=torch.bfloat16, device=card)
        s = torch.cuda.Stream(device=card)
        with torch.cuda.stream(s):
            rc = lib.infinicclAllReduce(t2.data_ptr(), t2.data_ptr(), COUNT,
                                        dt_bf16, 0, comm,
                                        torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize(card)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            t2.fill_(float(rank + 1))
            rc = lib.infinicclAllReduce(t2.data_ptr(), t2.data_ptr(), COUNT,
                                        dt_bf16, 0, comm,
                                        torch.cuda.current_stream().cuda_stream)
        g.replay(); torch.cuda.synchronize(card)
        v1 = t2.clone()
        t2.fill_(99.0)
        g.replay(); torch.cuda.synchronize(card)
        ok = bool((v1 == expected).all()) and bool((t2 == expected).all())
        out[f"capture_stream_r{rank}"] = {"ok": ok, "after1": float(v1[0]),
                                          "after2": float(t2[0]), "rc": rc}
        out[f"done_r{rank}"] = True
    except Exception as e:
        out[f"error_r{rank}"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()

ths = [threading.Thread(target=worker, args=(r, DEVS[r])) for r in range(NR)]
for th in ths: th.start()
for th in ths: th.join()
print("PROBE_RESULT " + json.dumps(out, default=str))


