#!/usr/bin/env python3
"""Micro-test (no model, <1 GB): does at::matmul_out replay correctly when captured by InfiniRT-style RAW capture
(hcStreamBeginCapture/EndCapture/Instantiate/Launch via ctypes) on this stack? Control: torch.cuda.graph capture of the same op.
Usage: HCCLnotneeded; GPU via HPCC_VISIBLE_DEVICES.   Verdict lines start with MT-RESULT."""
import ctypes, os, time, torch
torch.cuda.set_device(0)
rt = ctypes.CDLL("libhcruntime.so")
rt.hcStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
rt.hcStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
rt.hcStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
rt.hcGraphInstantiate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
rt.hcGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
rt.hcGraphDestroy.argtypes = [ctypes.c_void_p]
rt.hcStreamDestroy.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
RT_GLOBAL, RT_THREADLOCAL, RT_RELAXED = 0, 1, 2
M, K, N = 4096, 2048, 1024

def run_case(label, mode, use_torch_graph=False):
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16); b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16); c.zero_()
    # warmup (plans/workspaces)
    for _ in range(3): torch.matmul(a, b, out=c)
    torch.cuda.synchronize(); ref0 = c.clone()
    # change inputs AFTER warmup so a stale plan/workspace would show
    a.copy_(torch.randn_like(a)); b.copy_(torch.randn_like(b)); torch.cuda.synchronize()
    if use_torch_graph:
        g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            with torch.cuda.graph(g):
                torch.matmul(a, b, out=c)
        launch = lambda: g.replay()
    else:
        st = ctypes.c_void_p(); rt.hcStreamCreate(ctypes.byref(st))
        stream = torch.cuda.ExternalStream(st.value) if hasattr(torch.cuda, "ExternalStream") else None
        ctx = torch.cuda.stream(stream) if stream is not None else None
        if ctx: ctx.__enter__()
        rc = rt.hcStreamBeginCapture(st, mode); assert rc == 0, f"BeginCapture rc={rc}"
        torch.matmul(a, b, out=c)        # recorded on st
        ge = ctypes.c_void_p(); rc = rt.hcStreamEndCapture(st, ctypes.byref(ge)); assert rc == 0, f"EndCapture rc={rc}"
        exe = ctypes.c_void_p(); rc = rt.hcGraphInstantiate(ctypes.byref(exe), ge, None, 0, 0); assert rc == 0, f"Instantiate rc={rc}"
        rt.hcGraphDestroy(ge)
        launch = lambda: rt.hcGraphLaunch(exe, st)
        if ctx: ctx.__exit__(None, None, None)
    results = []
    for rep in range(3):
        a.copy_(torch.randn_like(a)); b.copy_(torch.randn_like(b)); c.zero_(); torch.cuda.synchronize()
        ref = (a.float() @ b.float())                      # eager reference on fresh inputs
        launch(); torch.cuda.synchronize()
        err = (c.float() - ref).abs().max().item(); rel = err / ref.abs().max().item()
        results.append(rel)
    print(f"MT-RESULT {label}: max rel err per replay = {['%.2e' % r for r in results]} -> {'OK (replay computes fresh inputs)' if max(results) < 0.05 else 'HOLLOW/STALE (replay does not see new inputs)'}", flush=True)

t = time.time(); run_case("torch.cuda.graph (control: allocator in capture mode)", RT_GLOBAL, use_torch_graph=True); print(f"  ({time.time()-t:.1f}s)")
for mode, name in ((RT_RELAXED, "relaxed"), (RT_THREADLOCAL, "thread_local"), (RT_GLOBAL, "global")):
    t = time.time()
    try: run_case(f"raw hcStream capture, mode={name} (InfiniRT style)", mode)
    except Exception as e: print(f"MT-RESULT raw {name}: EXCEPTION {type(e).__name__}: {str(e)[:160]}")
    print(f"  ({time.time()-t:.1f}s)")
# also: does a matmul allocate during capture at all? (allocator stats around a raw capture)
torch.cuda.synchronize(); alloc0 = torch.cuda.memory_stats()["allocation.all.allocated"]
st = ctypes.c_void_p(); rt.hcStreamCreate(ctypes.byref(st)); rc = rt.hcStreamBeginCapture(st, RT_RELAXED)
a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16); b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16); c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
torch.matmul(a, b, out=c); ge = ctypes.c_void_p(); rt.hcStreamEndCapture(st, ctypes.byref(ge)); rt.hcGraphDestroy(ge)
torch.cuda.synchronize(); alloc1 = torch.cuda.memory_stats()["allocation.all.allocated"]
print(f"MT-RESULT allocator: caching-allocator allocations during raw capture = {alloc1 - alloc0} (0 => matmul uses no per-call workspace from the torch pool)")

