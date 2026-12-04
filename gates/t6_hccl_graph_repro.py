"""takeover-4 lever 1a 鈥?minimal HCCL-in-graph replay repro, no model. Isolates the capture API from the rank shape.

Each rank r: x_r = full((N,), r+1, bf16). Graph body = 96 x [allreduce(x) -> y ; y -> x]. Expected x == 1+2+3+4 = 10.0
(bf16-exact) on every rank after ONE replay; x is a fixed point so k replays must also give 10.0. Inputs are reset with a
non-captured kernel between replays (x = r+1, y = 0) so a graph that replays stale outputs is caught.

Arms (each isolates ONE variable from the one above it):
  proc_torch      4 processes, torch PG allreduce, torch.cuda.graph          <- vLLM shape (F1)             [control]
  thread_tg       4 threads,  plain hcclCommInitRank comms (ctypes), torch.cuda.graph (Relaxed, torch's default)
  thread_raw      4 threads,  same comms, raw hcStreamBeginCapture(Relaxed)  <- InfiniRT's capture shape
  thread_raw_tl   as thread_raw with hcStreamCaptureModeThreadLocal

Design note: a torch ProcessGroupNCCL per THREAD cannot be built from Python on this build (takeover-3: raw ctor hangs,
helper PG hangs at allreduce) 鈥?so the thread arms use plain hccl comms and vary ONLY the capture API. The question they
answer is exactly the 1c question: does the capture API (not the rank shape, not the comm) decide replay determinism.

usage: t6_hccl_graph_repro.py ARM [--gpus 4,5,6,7] [--port 29711] [--replays 31] [--iters 3]
Fixed store port (F10). No pid-derived ports. Thread arms share ONE barrier.
"""
import argparse, ctypes, datetime, os, sys, threading, time
import torch, torch.distributed as dist
import torch.multiprocessing as mp

ap = argparse.ArgumentParser()
ap.add_argument("arm", choices=["proc_torch", "thread_tg", "thread_raw", "thread_raw_tl"])
ap.add_argument("--gpus", default="4,5,6,7")
ap.add_argument("--port", type=int, default=29711)
ap.add_argument("--replays", type=int, default=31)
ap.add_argument("--iters", type=int, default=3, help="independent graph captures per run (determinism sample)")
ap.add_argument("--n", type=int, default=2048)
ap.add_argument("--ar-per-graph", type=int, default=96)
ap.add_argument("--warm", type=int, default=20)
a = ap.parse_args()
GPUS = [int(x) for x in a.gpus.split(",")]
WORLD = len(GPUS)
HCCL_BF16, HCCL_SUM = 9, 0          # hccl.h: hcclBfloat16 = 9, hcclSum = 0
CAP_THREADLOCAL, CAP_RELAXED = 1, 2  # hc_runtime_types.h:2625-2628 (Global=0)
EXPECT = float(WORLD * (WORLD + 1) // 2)
LOG_LOCK = threading.Lock()

def log(rank, msg):
    with LOG_LOCK:
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] r{rank} {msg}", flush=True)

class Uid(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_char * 128)]      # hccl.h: HCCL_UNIQUE_ID_BYTES = 128

_hccl = None
def hccl():
    global _hccl
    if _hccl is None:
        _hccl = ctypes.CDLL("libhccl.so")
        _hccl.hcclGetUniqueId.argtypes = [ctypes.POINTER(Uid)]
        _hccl.hcclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, Uid, ctypes.c_int]
        _hccl.hcclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_void_p, ctypes.c_void_p]
        _hccl.hcclAllReduce.restype = ctypes.c_int
        _hccl.hcclGetErrorString.argtypes = [ctypes.c_int]
        _hccl.hcclGetErrorString.restype = ctypes.c_char_p
        _rt = ctypes.CDLL("libhcruntime.so")
        _rt.hcStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _rt.hcStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        _rt.hcGraphInstantiate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p,
                                           ctypes.c_size_t, ctypes.c_uint]
        _rt.hcGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        _rt.hcGraphDestroy.argtypes = [ctypes.c_void_p]
        _hccl._rt = _rt
    return _hccl

def check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} rc={rc} {hccl().hcclGetErrorString(rc).decode(errors='replace')}")

# ---------------- plain HCCL comms (what InfiniRT's libinfiniccl shim builds) ----------------
RAW = {}
_UID, _UID_LOCK = None, threading.Lock()
def raw_comm(rank):
    """Each rank thread inits ITS OWN comm on ITS OWN device (hcclCommInitRank binds to the caller's current
    device). Only the unique-id draw is serialised 鈥?hcclCommInitRank itself is a barrier across ranks, so it
    must NOT be called under a lock (rank 0 would hold the lock while waiting for ranks 1..3 to enter)."""
    global _UID
    with _UID_LOCK:
        if _UID is None:
            _UID = Uid()
            check(hccl().hcclGetUniqueId(ctypes.byref(_UID)), "hcclGetUniqueId")
        uid = _UID
    c = ctypes.c_void_p(); t = time.time()
    check(hccl().hcclCommInitRank(ctypes.byref(c), WORLD, uid, rank), f"hcclCommInitRank r{rank}")
    RAW[rank] = c.value
    log(rank, f"hcclCommInitRank ok {time.time()-t:.1f}s")
    return c.value

def ar_raw(x, y, comm, stream_ptr):
    check(hccl().hcclAllReduce(x.data_ptr(), y.data_ptr(), x.numel(), HCCL_BF16, HCCL_SUM, comm, stream_ptr), "hcclAllReduce")
    x.copy_(y)   # copy-back on the current (capturing) stream

def stream_ptr():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

# ---------------- one rank's work ----------------
def run_rank(rank, barrier, comm):
    t = time.time()
    torch.cuda.set_device(rank)                   # VISIBLE_DEVICES renumbers 0..3 in-process
    log(rank, f"ctx {time.time()-t:.1f}s"); t = time.time()
    h = hccl()
    x = torch.full((a.n,), float(rank + 1), dtype=torch.bfloat16, device="cuda")
    y = torch.zeros_like(x)
    x0 = x.clone()
    expect = torch.full((a.n,), EXPECT, dtype=torch.bfloat16, device="cuda")
    torch.cuda.synchronize()
    log(rank, f"alloc {time.time()-t:.1f}s"); t = time.time()
    is_proc = a.arm == "proc_torch"

    for _ in range(a.warm):                        # prime HCCL plans / streams / proxies before any capture
        if is_proc:
            dist.all_reduce(x)
        else:
            ar_raw(x, y, comm, stream_ptr())
        x.copy_(x0)
    torch.cuda.synchronize()
    log(rank, f"warm x{a.warm} ok {time.time()-t:.1f}s"); t = time.time()
    barrier.wait()

    results = []
    for it in range(a.iters):
        x.copy_(x0); y.zero_(); torch.cuda.synchronize()
        g, raw_exec, cm = None, None, None
        try:
            if is_proc or a.arm == "thread_tg":
                g = torch.cuda.CUDAGraph()
                s = torch.cuda.Stream()
                t = time.time()
                with torch.cuda.stream(s):
                    # capture_error_mode="relaxed" == InfiniRT's default, so this arm isolates the CAPTURE API
                    # (torch.cuda.graph vs raw hcStream*), not the mode. (4 threads capturing concurrently in
                    # "global" mode would reject each other's unsafe work; "thread_local" is arm thread_raw_tl.)
                    with torch.cuda.graph(g, capture_error_mode="relaxed"):
                        for _ in range(a.ar_per_graph):
                            if is_proc:
                                y.copy_(x); dist.all_reduce(y)     # OUT-OF-PLACE: 96 in-place sums would compound to 4^96*x0 = inf (bf16)
                            else:
                                ar_raw(x, y, comm, stream_ptr())
                torch.cuda.synchronize()
                log(rank, f"it{it} torch.cuda.graph capture {time.time()-t:.2f}s")
            else:                                  # thread_raw / thread_raw_tl: InfiniRT's raw capture
                # Capture on a SIDE stream: the legacy default stream rejects capture (hcStreamBeginCapture rc=900).
                s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
                cm = torch.cuda.stream(s); cm.__enter__(); t = time.time()
                st = stream_ptr()
                mode = CAP_RELAXED if a.arm == "thread_raw" else CAP_THREADLOCAL
                check(h._rt.hcStreamBeginCapture(st, mode), "hcStreamBeginCapture")
                try:
                    for _ in range(a.ar_per_graph):
                        ar_raw(x, y, comm, st)
                finally:
                    ge = ctypes.c_void_p()
                    rc = h._rt.hcStreamEndCapture(st, ctypes.byref(ge))
                check(rc, "hcStreamEndCapture")
                exe = ctypes.c_void_p()
                check(h._rt.hcGraphInstantiate(ctypes.byref(exe), ge.value, None, 0, 0), "hcGraphInstantiate")
                h._rt.hcGraphDestroy(ge.value)
                raw_exec = exe.value
                cm.__exit__(None, None, None); cm = None; torch.cuda.synchronize()
                log(rank, f"it{it} raw capture {time.time()-t:.2f}s mode={mode}")
        except Exception as e:
            if cm is not None:
                try: cm.__exit__(None, None, None)
                except Exception: pass
            log(rank, f"it{it} CAPTURE FAILED {type(e).__name__}: {str(e)[:140]}")
            results.append("capture_fail"); barrier.wait(); continue
        barrier.wait()
        log(rank, f"it{it} captured, replaying")
        ok, bad = True, ""
        for k in range(a.replays):
            x.copy_(x0); y.zero_()
            try:
                if g is not None:
                    g.replay()
                else:
                    check(h._rt.hcGraphLaunch(ctypes.c_void_p(raw_exec), stream_ptr()), "hcGraphLaunch")
                torch.cuda.synchronize()
            except Exception as e:
                ok, bad = False, f"REPLAY FAULT it{it} k{k} {type(e).__name__}: {str(e)[:120]}"; break
            if not torch.equal(y, expect) or not torch.equal(x, x0):   # every arm writes the sum into y; x must be untouched
                ok, bad = False, f"WRONG it{it} k{k} y[:4]={y[:4].tolist()} (expect {EXPECT}) x0ok={torch.equal(x, x0)}"; break
        results.append(f"ok{a.replays}" if ok else "FAIL")
        if not ok:
            log(rank, bad)
        barrier.wait()
    log(rank, f"RESULT arm={a.arm} iters={results}")
    barrier.wait()

# ---------------- shapes ----------------
class ThreadBarrier:
    def __init__(self, n): self.b = threading.Barrier(n)
    def wait(self):
        self.b.wait(timeout=900)
        if self.b.broken:
            raise RuntimeError("rank barrier broken (a rank died)")

def run_proc(rank):                               # mp.spawn passes the rank index
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{a.port}", rank=rank, world_size=WORLD)
    glo = dist.new_group(backend="gloo")
    class B:
        def wait(self): dist.barrier(group=glo)
    try:
        run_rank(rank, B(), None)
    finally:
        try: dist.destroy_process_group()
        except Exception: pass

def run_threads():
    barrier = ThreadBarrier(WORLD)
    errs = []
    def worker(rank):
        try:
            torch.cuda.set_device(rank)          # bind the thread's device BEFORE its comm init
            comm = raw_comm(rank)
            run_rank(rank, barrier, comm)
        except Exception as e:
            errs.append((rank, repr(e)[:200])); log(rank, f"FAIL {e!r}"[:220])
            try: barrier.b.abort()          # release the others instead of hanging them
            except Exception: pass
    ts = [threading.Thread(target=worker, args=(r,), daemon=True) for r in range(WORLD)]
    [t.start() for t in ts]
    for t in ts:
        t.join(timeout=1500)
    alive = [i for i, t in enumerate(ts) if t.is_alive()]
    if alive:
        print(f"THREADS STUCK ranks={alive} (device-side hang in a rank) 鈥?treating as FAIL", flush=True)
        os._exit(2)
    if errs:
        print(f"THREADS FAIL {errs}", flush=True); sys.exit(1)

if __name__ == "__main__":
    t0 = time.time()
    if a.arm == "proc_torch":
        mp.spawn(run_proc, args=(), nprocs=WORLD, join=True)
    else:
        run_threads()
    print(f"ARM {a.arm} DONE in {time.time() - t0:.1f}s", flush=True)

