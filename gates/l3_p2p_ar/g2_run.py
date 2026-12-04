import ctypes, faulthandler, os, threading, traceback, torch

faulthandler.enable()
SO = "/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_p2p_ar.so"
WORLD = int(os.environ.get("G1_WORLD", "2"))
GPUS = [int(x) for x in os.environ.get("G1_GPUS", "4,5").split(",")][:WORLD]
NITER = int(os.environ.get("G1_ITER", "10"))
SIZE = int(os.environ.get("G1_SIZE", "4096"))
lib = ctypes.CDLL(SO)
vp = ctypes.c_void_p
for name, rest, args in [
    ("g1_set_device", ctypes.c_int, [ctypes.c_int]),
    ("g1_malloc", ctypes.c_int, [ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(vp)]),
    ("g1_ev_create", vp, [ctypes.c_int]),
    ("g1_ev_record", ctypes.c_int, [vp, vp]),
    ("g1_ev_wait", ctypes.c_int, [vp, vp]),
    ("g1_memcpy_peer", ctypes.c_int, [vp, vp, ctypes.c_size_t, vp]),
    ("g2_reduce", ctypes.c_int, [vp, vp, ctypes.c_int, ctypes.c_int, vp]),
]:
    fn = getattr(lib, name)
    fn.restype = rest
    fn.argtypes = args

errors = []
def log(m):
    print(m, flush=True)
results = [None] * WORLD
barrier = threading.Barrier(WORLD)
slots = {}     # rank -> device ptr of its staging region (W * SIZE floats)
evs = {}       # rank -> event

def rank_main(r):
    try:
        dev = GPUS[r]
        torch.cuda.set_device(dev)
        lib.g1_set_device(dev)
        stage = vp()
        bytes_ = WORLD * SIZE * 4
        assert lib.g1_malloc(dev, bytes_, ctypes.byref(stage)) == 0
        assert lib.g1_memcpy_peer(vp(stage.value), vp(0), 0, vp(0)) in (0, 1) or True
        slots[r] = stage.value
        ev = lib.g1_ev_create(dev)
        assert ev, f"ev_create r{r}"
        evs[r] = ev
        t_in = torch.arange(1, SIZE + 1, device="cuda", dtype=torch.float32) * (r + 1)
        t_out = torch.empty_like(t_in)
        base = torch.arange(1, SIZE + 1, device="cuda", dtype=torch.float32)
        expected = sum((base * (p + 1) for p in range(WORLD)), torch.zeros_like(base)).cpu()
        stream = torch.cuda.default_stream(dev).cuda_stream
        barrier.wait()  # all slots registered
        import numpy as np
        slots_host = np.zeros(8, dtype=np.uint64)
        for p in range(WORLD):
            # reduce source pointer must aim at slot p inside region p
            slots_host[p] = slots[p] + p * SIZE * 4
        slots_dev = slots_host.ctypes.data  # host int64[8]; wrapper copies values into kernel args
        barrier.wait()
        bad = 0
        for it in range(NITER):
            for p in range(WORLD):
                dst = vp(slots[p] + r * SIZE * 4)  # slot r inside peer p's staging region
                rc = lib.g1_memcpy_peer(dst, vp(t_in.data_ptr()), SIZE * 4, vp(stream))
                if rc != 0:
                    errors.append(f"r{r} it{it} memcpy->p{p} rc={rc}")
            if os.environ.get("G1_USE_EVENTS"):
                rc = lib.g1_ev_record(evs[r], vp(stream))
                if rc != 0:
                    errors.append(f"r{r} it{it} ev_record rc={rc}")
                for p in range(WORLD):
                    if p != r:
                        lib.g1_ev_wait(evs[p], vp(stream))
            else:
                barrier.wait()  # host-side ordering (eager gate only)
                barrier.wait()  # ensure both sides issued their memcpys
            rc = lib.g2_reduce(slots_dev, vp(t_out.data_ptr()), SIZE, WORLD, vp(stream))
            if rc != 0:
                errors.append(f"r{r} it{it} reduce rc={rc}")
                break
            torch.cuda.synchronize(dev)
            if it == 0 and os.environ.get("G1_P5DEBUG"):
                p5 = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_probe5.so")
                p5.probe5.restype = ctypes.c_int
                p5.probe5.argtypes = [vp, vp, vp, vp]
                o1 = torch.zeros(1, device="cuda", dtype=torch.float32)
                rc5 = p5.probe5(vp(t_in.data_ptr()), vp(slots[(r + 1) % WORLD]), vp(o1.data_ptr()), vp(stream))
                torch.cuda.synchronize(dev)
                log(f"probe5 rc={rc5} t_in0={t_in[0].item()} peer_slot0={o1.item()} (expect t_in0+peer)")
            if it == 0:
                stg = torch.empty(WORLD * SIZE, device="cuda", dtype=torch.float32)
                lib.g1_memcpy_peer(vp(stg.data_ptr()), vp(slots[r]), WORLD * SIZE * 4, vp(stream))
                torch.cuda.synchronize(dev)
                log("my staging=" + str(stg.tolist()))
                log("t_out=" + str(t_out[:4].tolist()) + " expected=" + str(expected.to(dev)[:4].tolist()))
                log("my slots=" + str(torch.tensor([slots[p] for p in range(WORLD)], dtype=torch.int64).tolist()))
            if not torch.equal(t_out, expected.to(dev)):
                bad += 1
        results[r] = bad
        barrier.wait()
    except Exception as e:
        errors.append(f"r{r}: {type(e).__name__}: {e} @ {traceback.format_exc().splitlines()[-2].strip()}")
        try:
            barrier.abort()
        except Exception:
            pass

threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(WORLD)]
for t in threads:
    t.start()
for t in threads:
    t.join()
mism = sum(x for x in results if isinstance(x, int))
print(f"MEAR world={WORLD} gpus={GPUS} iters={NITER} size={SIZE}f32 mismatches={mism} errors={errors[:5]}")
print("G2-EAGER-PASS" if not errors and mism == 0 and all(isinstance(x, int) for x in results) else "G2-EAGER-FAIL")
