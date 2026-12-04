import ctypes, numpy as np, torch

ar = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_p2p_ar.so")
ar.g2_reduce.restype = ctypes.c_int
ar.g2_reduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
ar.g1_ev_create.restype = ctypes.c_void_p
ar.g1_ev_create.argtypes = [ctypes.c_int]
ar.g1_ev_record.restype = ctypes.c_int
ar.g1_ev_record.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
ar.g1_ev_wait.restype = ctypes.c_int
ar.g1_ev_wait.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
ar.g1_memcpy_peer.restype = ctypes.c_int
ar.g1_memcpy_peer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
vp = ctypes.c_void_p

torch.cuda.set_device(6)
a = torch.full((4,), 1.0, device="cuda:6", dtype=torch.float32)
b = torch.full((4,), 2.0, device="cuda:7", dtype=torch.float32)
out = torch.zeros(4, device="cuda:6", dtype=torch.float32)
s6 = torch.cuda.default_stream(6).cuda_stream
s7 = torch.cuda.default_stream(7).cuda_stream
ps = np.zeros(8, dtype=np.uint64)
ps[0] = a.data_ptr()
ps[1] = b.data_ptr()

# baseline (no events)
rc = ar.g2_reduce(vp(ps.ctypes.data), vp(out.data_ptr()), 4, 2, vp(s6))
torch.cuda.synchronize(6)
print("no-events out(3?)=", out.tolist())

# with cross-device event wait preceding the reduce
ev7 = ar.g1_ev_create(7)
b.fill_(5.0)
rc = ar.g1_ev_record(ev7, vp(s7))
rc = ar.g1_ev_wait(ev7, vp(s6))
rc = ar.g2_reduce(vp(ps.ctypes.data), vp(out.data_ptr()), 4, 2, vp(s6))
torch.cuda.synchronize(6)
print("after-event-wait out(7?)=", out.tolist())
