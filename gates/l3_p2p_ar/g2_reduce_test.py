import ctypes, numpy as np, torch

ar = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_p2p_ar.so")
ar.g2_reduce.restype = ctypes.c_int
ar.g2_reduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
vp = ctypes.c_void_p

torch.cuda.set_device(6)
a = torch.full((4,), 1.0, device="cuda:6", dtype=torch.float32)
b = torch.full((4,), 2.0, device="cuda:7", dtype=torch.float32)
out = torch.zeros(4, device="cuda:6", dtype=torch.float32)
stream = torch.cuda.default_stream(6).cuda_stream
ps = np.zeros(8, dtype=np.uint64)
ps[0] = a.data_ptr()
ps[1] = b.data_ptr()
rc = ar.g2_reduce(vp(ps.ctypes.data), vp(out.data_ptr()), 4, 2, vp(stream))
print("g2_reduce rc=", rc, "out(3?)=", out.tolist())
