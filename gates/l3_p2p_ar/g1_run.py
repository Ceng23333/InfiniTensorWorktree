import ctypes, faulthandler, os, threading, torch

faulthandler.enable()
SO = "/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_p2p_ar.so"
WORLD = int(os.environ.get("G1_WORLD", "4"))
GPUS = [int(x) for x in os.environ.get("G1_GPUS", "4,5,6,7").split(",")][:WORLD]
NITER = int(os.environ.get("G1_ITER", "100"))
SIZE = int(os.environ.get("G1_SIZE", "4096"))  # f32 elements
IPC_SZ = 80
lib = ctypes.CDLL(SO)
u8p = ctypes.POINTER(ctypes.c_uint8)
vp = ctypes.c_void_p
for name, rest, args in [
    ("g1_malloc", ctypes.c_int, [ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(vp)]),
    ("g1_ipc_handle", ctypes.c_int, [ctypes.c_int, vp, u8p]),
    ("g1_open_handle", ctypes.c_int, [ctypes.c_int, u8p, ctypes.POINTER(vp)]),
    ("g1_enable_peer", ctypes.c_int, [ctypes.c_int, ctypes.c_int]),
    ("g1_init", vp, [ctypes.POINTER(vp), vp, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]),
    ("g1_register", ctypes.c_int, [vp, ctypes.POINTER(vp)]),
    ("g1_allreduce_f32", ctypes.c_int, [vp, vp, vp, vp, ctypes.c_int]),
    ("g1_memset", ctypes.c_int, [ctypes.c_int, vp, ctypes.c_int, ctypes.c_size_t]),
    ("g1_sync", ctypes.c_int, [ctypes.c_int]),
]:
    fn = getattr(lib, name)
    fn.restype = rest
    fn.argtypes = args

errors = []
results = [None] * WORLD
barrier = threading.Barrier(WORLD)
handles = {}    # rank -> 80-byte ipc handle of its signal buffer
data_ptrs = {}  # rank -> device address of its input tensor
sig_raw = {}
_log_r = [-1]

def log(m):
    print("[r%d] %s" % (_log_r[0], m), flush=True)

def rank_main(r):
    _log_r[0] = r
    try:
        dev = GPUS[r]
        torch.cuda.set_device(dev)
        assert lib.g1_set_device(dev) == 0
        SZ_SIGNAL = 16 * 1024 * 1024   # Signal + 2-stage tmp space
        SZ_RANKDATA = 4096 * 128
        sb, rd = vp(), vp()
        assert lib.g1_malloc(dev, SZ_SIGNAL, ctypes.byref(sb)) == 0
        assert lib.g1_malloc(dev, SZ_RANKDATA, ctypes.byref(rd)) == 0
        assert lib.g1_memset(dev, vp(sb.value), 0, SZ_SIGNAL) == 0, "memset signal"
        assert lib.g1_memset(dev, vp(rd.value), 0, SZ_RANKDATA) == 0, "memset rankdata"
        h = (ctypes.c_uint8 * IPC_SZ)()
        assert lib.g1_ipc_handle(dev, sb, h) == 0, f"ipc_handle r{r}"
        handles[r] = bytes(h)
        handles[r] = bytes(h)
        barrier.wait()  # handles ready
        ptrs = (vp * WORLD)()
        for p in range(WORLD):
            if p == r:
                ptrs[p] = vp(sb.value)
            else:
                hh = (ctypes.c_uint8 * IPC_SZ).from_buffer_copy(handles[p])
                opened = vp()
                rc = lib.g1_open_handle(dev, hh, ctypes.byref(opened))
                assert rc == 0, f"open_handle r{r} peer{p} rc={rc}"
                ptrs[p] = opened
        for p in range(WORLD):
            if p != r:
                rc = lib.g1_enable_peer(dev, GPUS[p])
                if rc not in (0, 504):
                    errors.append(f"r{r}: enable_peer({GPUS[p]}) rc={rc}")
        ca = lib.g1_init(ctypes.cast(ptrs, ctypes.POINTER(vp)), rd, SZ_RANKDATA, r, WORLD)
        assert ca, f"g1_init failed r{r}"
        # input/output tensors, then exchange raw data pointers (single process)
        t_in = (torch.arange(1, SIZE + 1, device="cuda", dtype=torch.float32) * (r + 1))
        t_out = torch.empty_like(t_in)
        data_ptrs[r] = t_in.data_ptr()
        barrier.wait()  # data ptrs ready
        dptrs = (vp * WORLD)()
        for p in range(WORLD):
            dptrs[p] = vp(data_ptrs[p])
        assert lib.g1_register(ca, ctypes.cast(dptrs, ctypes.POINTER(vp))) == 0
        base = torch.arange(1, SIZE + 1, device="cuda", dtype=torch.float32)
        expected = sum((base * (p + 1) for p in range(WORLD)), torch.zeros_like(base)).cpu()
        stream = torch.cuda.current_stream().cuda_stream
        barrier.wait()
        log("entering allreduce loop")
        bad = 0
        for it in range(NITER):
            rc = lib.g1_allreduce_f32(ca, vp(stream), vp(t_in.data_ptr()), vp(t_out.data_ptr()), SIZE)
            if rc != 0:
                errors.append(f"r{r} it{it}: allreduce rc={rc}")
                break
            torch.cuda.synchronize()
            if not torch.equal(t_out, expected):
                bad += 1
        results[r] = bad
        barrier.wait()
    except Exception as e:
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
print(f"world={WORLD} gpus={GPUS} iters={NITER} size={SIZE}f32 mismatches={mism} errors={errors[:5]}")
print("G1-EAGER-PASS" if not errors and mism == 0 and all(isinstance(x, int) for x in results) else "G1-EAGER-FAIL")
