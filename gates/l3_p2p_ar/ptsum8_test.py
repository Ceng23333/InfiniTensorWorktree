import ctypes, torch

lib = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_probe5.so")
lib.ptsum8.restype = ctypes.c_int
lib.ptsum8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
vp = ctypes.c_void_p

torch.cuda.set_device(6)
a = torch.full((2,), 1.0, device="cuda:6", dtype=torch.float32)   # local on dev6
b = torch.full((2,), 2.0, device="cuda:7", dtype=torch.float32)   # remote on dev7
out = torch.zeros(1, device="cuda:6", dtype=torch.float32)
stream = torch.cuda.default_stream(6).cuda_stream
rc = lib.ptsum8(vp(a.data_ptr()), vp(b.data_ptr()), vp(out.data_ptr()), 4, 2, vp(stream))
torch.cuda.synchronize(6)
print("ptsum8 rc=", rc, "out(3?)=", out.tolist())
