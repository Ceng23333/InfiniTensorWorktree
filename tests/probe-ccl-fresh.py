#!/usr/bin/env python3
"""Phase 0 probe v3: FRESH c610-port infiniccl (qy device) inside torch CUDA graph.

Bindings per ccl-build/prefix/include/infiniccl/{comm.h,data_type.h}:
  uid = 4108 B; Init(int*, char***); BFloat16 dtype id = 9; op sum = 0.
Pre-loads fresh libinfinirt RTLD_GLOBAL before torch (soname trap).
"""
import ctypes, json, os, sys, threading, traceback

FX = "/fx"
PFX = os.environ.get("CCL_PREFIX", "/home/admin01/workspace_c610/ccl-build/prefix")

# pre-load fresh infinirt BEFORE torch (soname trap)
rt = ctypes.CDLL(PFX + "/lib/libinfinirt.so", mode=ctypes.RTLD_GLOBAL)
sd = getattr(rt, "_ZN6infini2rt7runtime9SetDeviceEi")
sd.argtypes = [ctypes.c_int]; sd.restype = ctypes.c_int

import torch  # noqa: E402

lib = ctypes.CDLL(PFX + "/lib/libinfiniccl.so")

class Uid(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_char * 4108)]

argc = ctypes.c_int(len(sys.argv))
argv = (ctypes.c_char_p * len(sys.argv))(*[a.encode() for a in sys.argv])
lib.infinicclInit.argtypes = [ctypes.POINTER(ctypes.c_int),
                              ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p))]
lib.infinicclInit.restype = ctypes.c_int
lib.infinicclGetUniqueId.argtypes = [ctypes.POINTER(Uid)]
lib.infinicclGetUniqueId.restype = ctypes.c_int
lib.infinicclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                      ctypes.c_int, Uid, ctypes.c_int]
lib.infinicclCommInitRank.restype = ctypes.c_int
lib.infinicclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p]
lib.infinicclAllReduce.restype = ctypes.c_int

lib.infinicclInit.argtypes = [ctypes.POINTER(ctypes.c_int),
                              ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p))]
_rc_argc = ctypes.c_int(len(sys.argv))
_rc_argv = (ctypes.c_char_p * len(sys.argv))(*[a.encode() for a in sys.argv])
_rci = lib.infinicclInit(ctypes.byref(_rc_argc),
                         ctypes.cast(_rc_argv,
                                     ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p))))
print("infinicclInit ->", _rci)

DT_BF16 = 9
OP_SUM = 0
DEVS = [0, 1]
NR = 2
COUNT = 2048

out = {}
barrier = threading.Barrier(2)
uid_blob = None

def worker(rank, dev):
    global uid_blob
    try:
        rc = sd(dev)
        assert rc == 0, f"SetDevice rc={rc}"
        card = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(card)

        if rank == 0:
            uid = Uid()
            rcu = lib.infinicclGetUniqueId(ctypes.byref(uid))
            assert rcu == 0, f"GetUniqueId rc={rcu}"
            uid_blob = bytes(uid.internal)
            comm = ctypes.c_void_p()
            rc = lib.infinicclCommInitRank(ctypes.byref(comm), NR, uid, 0)
            assert rc == 0, f"CommInitRank rc={rc}"
            barrier.wait()
        else:
            barrier.wait()
            uid = Uid()
            ctypes.memmove(uid.internal, uid_blob, 4108)
            comm = ctypes.c_void_p()
            rc = lib.infinicclCommInitRank(ctypes.byref(comm), NR, uid, rank)
            assert rc == 0, f"CommInitRank rc={rc}"
        barrier.wait()

        expected = float(1 + 2)
        # eager AR
        t = torch.full((COUNT,), float(rank + 1), dtype=torch.bfloat16, device=card)
        rc = lib.infinicclAllReduce(t.data_ptr(), t.data_ptr(), COUNT,
                                    DT_BF16, OP_SUM, comm, None)
        torch.cuda.synchronize(card)
        out[f"eager_r{rank}"] = {"rc": rc, "ok": bool((t == expected).all())}

        # capture probe
        t2 = torch.zeros((COUNT,), dtype=torch.bfloat16, device=card)
        s = torch.cuda.Stream(device=card)
        with torch.cuda.stream(s):
            rc = lib.infinicclAllReduce(t2.data_ptr(), t2.data_ptr(), COUNT,
                                        DT_BF16, OP_SUM, comm,
                                        torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize(card)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            t2.fill_(float(rank + 1))
            rc = lib.infinicclAllReduce(t2.data_ptr(), t2.data_ptr(), COUNT,
                                        DT_BF16, OP_SUM, comm,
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


