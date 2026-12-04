import ctypes, torch
torch.cuda.init()
lib = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg0_spike.so")
lib.spike_add.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int, ctypes.c_void_p]
n = 1024
a = torch.arange(n, device="cuda", dtype=torch.float32)
b = torch.ones(n, device="cuda", dtype=torch.float32)
out = torch.empty_like(a)
stream = torch.cuda.current_stream().cuda_stream
rc = lib.spike_add(a.data_ptr(), b.data_ptr(), out.data_ptr(), n, stream)
torch.cuda.synchronize()
ok = torch.equal(out, a + 1)
res = "PASS" if rc == 0 and ok else "FAIL"
print("rc=%s ok=%s sample=%s g0=%s" % (rc, ok, out[:4].tolist(), res))
