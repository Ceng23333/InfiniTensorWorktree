import ctypes, os, threading, torch

lib = ctypes.CDLL("/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libg1_probe.so")
lib.probe_read.restype = ctypes.c_int
lib.probe_read.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
IPC_SZ = 80
u8p = ctypes.POINTER(ctypes.c_uint8)
vp = ctypes.c_void_p
torch.cuda.init()

handles = {}
results = [None] * 2

def main(i, dev):
    torch.cuda.set_device(dev)
    t = (torch.ones(4, device="cuda", dtype=torch.float32) * (i + 1))
    h = (ctypes.c_uint8 * IPC_SZ)()
    torch.cuda.ipc_handle_ = None
    # get IPC handle via torch's own cache? not available; use cudart through our probe lib path
    # simpler: use torch.cuda.get_ipc_handle? not exposed; do cudaMalloc'd tensor via data_ptr is fine for IPC
    # use the runtime API through ctypes on libcudart? MetaX maps; instead reuse: torch.multiprocessing doesn't help in-thread.
    results[i] = t

# Plan B: torch tensors live in caching allocator; IPC handle needs base alloc.
# Use our earlier approach: allocate via cuLaunch-free path: torch.cuda.memory._get_ipc_handle? skip.
print("need IPC via runtime API; probing with plain pointers first (same process):")
torch.cuda.set_device(5)
t0 = torch.ones(4, device="cuda:4", dtype=torch.float32) * 7
t1out = torch.zeros(2, device="cuda:5", dtype=torch.float32)
rc = lib.probe_read(vp(t0.data_ptr()), vp(t1out.data_ptr()), vp(torch.cuda.current_stream(5).cuda_stream))
torch.cuda.synchronize(5)
print("probe rc=", rc, "out=", t1out.tolist())
