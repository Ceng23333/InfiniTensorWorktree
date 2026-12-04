import ctypes, torch

lib = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_probe5.so")
lib.probe5.restype = ctypes.c_int
lib.probe5.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.probe5_alloc.restype = ctypes.c_int
lib.probe5_alloc.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
vp = ctypes.c_void_p

torch.cuda.set_device(5)  # kernel will run on dev 5 (writer side current device)
ta = torch.full((2,), 10.0, device="cuda:4", dtype=torch.float32)  # torch alloc on dev4
raw = vp()
rc = lib.probe5_alloc(4, 32, ctypes.byref(raw))  # wrapper cudaMalloc on dev4
print("alloc rc=", rc, "ptr=", hex(raw.value or 0))
# fill it via runtime memcpy from a dev4 tensor
src = torch.full((2,), 20.0, device="cuda:4", dtype=torch.float32)
ar = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_p2p_ar.so")
ar.g1_memcpy_peer.restype = ctypes.c_int
ar.g1_memcpy_peer.argtypes = [vp, vp, ctypes.c_size_t, vp]
print("fill rc=", ar.g1_memcpy_peer(raw, vp(src.data_ptr()), 8, vp(torch.cuda.default_stream(4).cuda_stream)))
torch.cuda.synchronize(4)

out = torch.zeros(1, device="cuda:5", dtype=torch.float32)
stream5 = torch.cuda.default_stream(5).cuda_stream
rc = lib.probe5(vp(ta.data_ptr()), raw, vp(out.data_ptr()), vp(stream5))
torch.cuda.synchronize(5)
print("probe5 rc=", rc, "out(10+20=30?)=", out.tolist())
