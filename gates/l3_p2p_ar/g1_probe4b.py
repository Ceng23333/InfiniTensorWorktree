import ctypes, torch

lib = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_probe4.so")
lib.probe_ev_create.restype = ctypes.c_void_p
lib.probe_ev_create.argtypes = [ctypes.c_int]
lib.probe_ev_record.restype = ctypes.c_int
lib.probe_ev_record.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
lib.probe_ev_wait.restype = ctypes.c_int
lib.probe_ev_wait.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
vp = ctypes.c_void_p

torch.cuda.init()
s4 = torch.cuda.default_stream(4)
s5 = torch.cuda.default_stream(5)
t4 = torch.zeros(4, device="cuda:4", dtype=torch.float32)

ev = lib.probe_ev_create(4)
assert ev, "event create failed"

with torch.cuda.stream(s4):
    # writer: on dev4 stream, write into t4 (local dev4 memory)
    t4.fill_(99.0)
    # runtime peer copy: dev4 -> a dev5 buffer? For ordering test we only need event semantics.
    rc_rec = lib.probe_ev_record(vp(ev), vp(s4.cuda_stream))

# dev5 stream waits on the dev4 event, then does work
with torch.cuda.stream(s5):
    rc_wait = lib.probe_ev_wait(vp(ev), vp(s5.cuda_stream))
    scratch = torch.zeros(4, device="cuda:5", dtype=torch.float32)
    torch.cuda.current_stream(5).synchronize()

s5.synchronize()
s4.synchronize()
print("[default-stream variant]")
print("record rc=", rc_rec, "wait rc=", rc_wait)

# order test: fill t4 AFTER recording the event? no - reverse: make dev5 write into dev4 buffer
# after waiting, then check the write landed (via memcpy path, not kernel).
target = torch.zeros(4, device="cuda:4", dtype=torch.float32)
src = torch.full((4,), 7.0, device="cuda:5", dtype=torch.float32)

class PeerCopier:
    pass

# use probe3 lib for memcpy
p3 = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_probe3.so")
p3.probe_memcpy.restype = ctypes.c_int
p3.probe_memcpy.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]

with torch.cuda.stream(s5):
    lib.probe_ev_wait(vp(ev), vp(s5.cuda_stream))
    p3.probe_memcpy(4, vp(target.data_ptr()), 5, vp(src.data_ptr()), 16, vp(s5.cuda_stream))
s5.synchronize()
print("target after dev5-wait-then-copy:", target.tolist())
