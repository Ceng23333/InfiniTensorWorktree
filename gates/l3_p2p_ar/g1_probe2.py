import ctypes, torch

lib = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_probe2.so")
lib.probe_write.restype = ctypes.c_int
lib.probe_write.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
vp = ctypes.c_void_p
ar = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_p2p_ar.so")
ar.g1_enable_peer.restype = ctypes.c_int
ar.g1_enable_peer.argtypes = [ctypes.c_int, ctypes.c_int]

# writer on GPU 5 writes 42.0 into GPU 4's buffer
torch.cuda.set_device(5)
target = torch.zeros(2, device="cuda:4", dtype=torch.float32)
print("enable_peer(5->4) rc=", ar.g1_enable_peer(5, 4))
stream5 = torch.cuda.current_stream(5).cuda_stream
rc = lib.probe_write(vp(target.data_ptr()), vp(stream5))
torch.cuda.synchronize(5)
print("write rc=", rc, "target=", target.tolist())
