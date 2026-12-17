#!/usr/bin/env python3
"""Phase 0 probe: infiniccl AllReduce inside torch CUDA graph capture (Route A).

Single process, two threads (vendor pattern), cards 0/1. Checks:
  1. eager allreduce correctness (bf16, sum)
  2. torch.cuda.graph capture containing fill + infiniccl AR with the
     capturing stream passed explicitly -> replay must produce FRESH results
  3. same capture but stream=NULL (HCCL internal sync) -> expect fail/skip
Writes PROBE_RESULT line for the shell wrapper.
"""
import ctypes, json, os, sys, threading, traceback

FX = "/fx"
import ctypes
# Pre-load the HCCL-variant infinirt BEFORE torch pulls the old soname into
# the namespace (torch's sdk libs load a libinfinirt.so without
# infinirtGetDevice; loader then satisfies libinfiniccl with it -> OSError).
ctypes.CDLL("/r2b/ccl-hccl/lib/libinfinirt.so", mode=ctypes.RTLD_GLOBAL)
sys.path.insert(0, os.path.join(FX, "m16-rt", "tests"))
import torch
import m9ccl

DEVS = [0, 1]
NR = 2
COUNT = 2048  # probe shape; real hidden_size audited separately
LIBIRT = "/r2b/infini-root/lib/libinfinirt.so"

SETDEV = ctypes.CDLL(LIBIRT)._ZN6infini2rt7runtime9SetDeviceEi
SETDEV.argtypes = [ctypes.c_int]; SETDEV.restype = ctypes.c_int

results = {}
uid_blob = None
barrier = threading.Barrier(2)

def worker(rank, dev, out):
    try:
        rc = SETDEV(dev)
        assert rc == 0, f"SetDevice rc={rc}"
        ccl = m9ccl.CCL()
        if rank == 0:
            uid = m9ccl.UniqueId()
            rcu = ccl.lib.infinicclGetUniqueId(ctypes.byref(uid))
            assert rcu == 0, f"GetUniqueId rc={rcu}"
            comm0, rc0 = ccl.comm_init_rank(NR, uid, 0)
            assert rc0 == 0, f"comm_init_rank rc={rc0}"
            out["uid_blob"] = bytes(uid.internal)
            comm = comm0
            barrier.wait()
        else:
            barrier.wait()
            uid = m9ccl.UniqueId()
            ctypes.memmove(uid.internal, out["uid_blob"], m9ccl.UNIQUE_ID_BYTES)
            comm, rc = ccl.comm_init_rank(NR, uid, rank)
            assert rc == 0, f"comm_init_rank rc={rc}"
        card = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(card)
        barrier.wait()

        # 1) eager AR correctness
        t = torch.full((COUNT,), float(rank + 1), dtype=torch.bfloat16, device=card)
        rc = ccl.allreduce(t.data_ptr(), t.data_ptr(), COUNT,
                           m9ccl.DT["bfloat16"], m9ccl.OP["sum"], comm)
        torch.cuda.synchronize(card)
        ok_eager = bool((t == float(1 + 2)).all())
        out[f"eager_r{rank}"] = {"rc": rc, "ok": ok_eager}

        # 2) capture probe: fill + AR(stream=current) inside graph, replay x2
        t2 = torch.zeros((COUNT,), dtype=torch.bfloat16, device=card)
        s = torch.cuda.Stream(device=card)
        with torch.cuda.stream(s):
            rc = ccl.allreduce(t2.data_ptr(), t2.data_ptr(), COUNT,
                               m9ccl.DT["bfloat16"], m9ccl.OP["sum"], comm,
                               stream=torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize(card)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            t2.fill_(float(rank + 1))
            rc = ccl.allreduce(t2.data_ptr(), t2.data_ptr(), COUNT,
                               m9ccl.DT["bfloat16"], m9ccl.OP["sum"], comm,
                               stream=torch.cuda.current_stream().cuda_stream)
        g.replay(); torch.cuda.synchronize(card)
        v1 = t2.clone()
        t2.fill_(99.0)  # prove replay overwrites
        g.replay(); torch.cuda.synchronize(card)
        ok_cap = bool((t2 == 3.0).all()) and bool((v1 == 3.0).all())
        out[f"capture_stream_r{rank}"] = {"rc": rc, "ok": ok_cap,
                                          "after1": float(v1[0]), "after2": float(t2[0])}

        # 3) control: stream=NULL variant (documented internal-sync; not capturable)
        t3 = torch.zeros((COUNT,), dtype=torch.bfloat16, device=card)
        rc = ccl.allreduce(t3.data_ptr(), t3.data_ptr(), COUNT,
                           m9ccl.DT["bfloat16"], m9ccl.OP["sum"], comm, stream=None)
        torch.cuda.synchronize(card)
        ok_null = bool((t3 == 3.0).all())
        out[f"eager_nullstream_r{rank}"] = {"rc": rc, "ok": ok_null}

        out[f"done_r{rank}"] = True
    except Exception as e:
        out[f"error_r{rank}"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()

out = {}
ths = [threading.Thread(target=worker, args=(r, DEVS[r], out)) for r in range(NR)]
for th in ths: th.start()
for th in ths: th.join()
print("PROBE_RESULT " + json.dumps(out, default=str))
