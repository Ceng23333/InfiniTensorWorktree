"""G2b: capture the MEAR collective into device graphs and verify replay determinism.

Ready-to-run once side-stream creation works on the pod (queue-block pool recovered).
Usage: G1_WORLD=2 G1_GPUS=6,7 G2B_REPLAY=100 python g2b_capture.py
"""
import ctypes, faulthandler, os, threading, numpy as np, torch

faulthandler.enable()
AR = "/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_p2p_ar.so"
WORLD = int(os.environ.get("G1_WORLD", "2"))
GPUS = [int(x) for x in os.environ.get("G1_GPUS", "6,7").split(",")][:WORLD]
REPLAY = int(os.environ.get("G2B_REPLAY", "100"))
SIZE = int(os.environ.get("G1_SIZE", "4096"))
lib = ctypes.CDLL(AR)
vp = ctypes.c_void_p
for name, rest, args in [
    ("g1_set_device", ctypes.c_int, [ctypes.c_int]),
    ("g1_malloc", ctypes.c_int, [ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(vp)]),
    ("g1_memcpy_peer", ctypes.c_int, [vp, vp, ctypes.c_size_t, vp]),
    ("g2_reduce", ctypes.c_int, [vp, vp, ctypes.c_int, ctypes.c_int, vp]),
    ("g1_ev_create", vp, [ctypes.c_int]),
    ("g1_ev_record", ctypes.c_int, [vp, vp]),
    ("g1_ev_wait", ctypes.c_int, [vp, vp]),
]:
    fn = getattr(lib, name)
    fn.restype = rest
    fn.argtypes = args

errors = []
results = [None] * WORLD
barrier = threading.Barrier(WORLD)
slots = {}
graph_slots = {}  # per-rank tensors captured in its graph

def rank_main(r):
    try:
        dev = GPUS[r]
        torch.cuda.set_device(dev)
        lib.g1_set_device(dev)
        stage = vp()
        assert lib.g1_malloc(dev, WORLD * SIZE * 4, ctypes.byref(stage)) == 0
        slots[r] = stage.value
        t_in = torch.zeros(SIZE, device="cuda", dtype=torch.float32)
        t_out = torch.empty_like(t_in)
        ps = np.zeros(8, dtype=np.uint64)
        barrier.wait()
        for p in range(WORLD):
            ps[p] = slots[p] + p * SIZE * 4
        stream = torch.cuda.Stream(dev)          # side stream - needs queue-block pool
        cap = torch.cuda.CUDAGraph()
        ps_t = torch.tensor(ps.tolist(), dtype=torch.int64)
        # capture: memcpy my input into every peer slot, then reduce (args fixed)
        with torch.cuda.graph(cap, stream=stream):
            for p in range(WORLD):
                dst = slots[p] + r * SIZE * 4
                rc = lib.g1_memcpy_peer(vp(dst), vp(t_in.data_ptr()), SIZE * 4, vp(stream.cuda_stream))
                if rc != 0: raise RuntimeError(f"memcpy rc={rc} step=p{p}")
            rc = lib.g2_reduce(vp(ps.ctypes.data), vp(t_out.data_ptr()), SIZE, WORLD, vp(stream.cuda_stream))
            if rc != 0: raise RuntimeError(f"reduce rc={rc}")
        barrier.wait()
        bad = 0
        for rep in range(REPLAY):
            t_in.copy_((torch.arange(1, SIZE + 1, device="cuda", dtype=torch.float32) * (r + 1)) + rep)
            base = torch.arange(1, SIZE + 1, device="cuda", dtype=torch.float32)
            expected = sum((base * (p + 1) for p in range(WORLD)), torch.zeros_like(base)) + rep * WORLD
            cap.replay()
            torch.cuda.synchronize(dev)
            if not torch.equal(t_out, expected.to(dev)):
                bad += 1
        results[r] = bad
        barrier.wait()
    except Exception as e:
        import traceback
        errors.append(f"r{r}: {type(e).__name__}: {e}")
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
print(f"G2B world={WORLD} gpus={GPUS} replay={REPLAY} size={SIZE}f32 mismatches={mism} errors={errors[:3]}")
print("G2B-CAPTURE-PASS" if not errors and mism == 0 and all(isinstance(x, int) for x in results) else "G2B-CAPTURE-FAIL")
