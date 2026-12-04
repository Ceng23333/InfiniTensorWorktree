import ctypes, torch

lib = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_probe3.so")
lib.probe3.restype = ctypes.c_int
lib.probe3.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
lib.probe_memcpy.restype = ctypes.c_int
lib.probe_memcpy.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
vp = ctypes.c_void_p

torch.cuda.set_device(5)
target = torch.zeros(8, device="cuda:4", dtype=torch.float32)
stream5 = torch.cuda.current_stream(5).cuda_stream

# variant A: three kernel write styles
rc = lib.probe3(vp(target.data_ptr()), vp(stream5))
torch.cuda.synchronize(5)
print("kernels rc=", rc, "target=", target.tolist())

# variant B: runtime-mediated peer D2D copy (writer device current)
src = torch.full((2,), 44.0, device="cuda:5", dtype=torch.float32)
rc = lib.probe_memcpy(4, vp(target.data_ptr()), 5, vp(src.data_ptr()), 8, vp(stream5))
torch.cuda.synchronize(5)
print("memcpy rc=", rc, "target=", target.tolist())
