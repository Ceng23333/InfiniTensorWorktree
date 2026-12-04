import ctypes
lib = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg2b_probe.so")
lib.probe_capture_default.restype = ctypes.c_int
lib.probe_capture_default.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
out = (ctypes.c_float * 16)()
for mode, name in [(0, "Global"), (1, "Relaxed"), (2, "ThreadLocal")]:
    rc = lib.probe_capture_default(6, mode, 3, out)
    vals = [round(out[i], 2) for i in range(4)]
    print(f"mode={name} rc={rc} out[:4]={vals} (expect [2,4,6,8])")
