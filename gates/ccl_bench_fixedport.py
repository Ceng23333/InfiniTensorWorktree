#!/usr/bin/env python3
"""4-rank all-reduce microbench on GPUs 4-7: torch.distributed (HCCL, process-per-rank via mp.spawn) vs libinfiniccl.
Fixed store port (F10 port bug). Env: UID_BYTES (infiniccl unique-id size; from build/prefix/include/infiniccl/comm.h),
GPUS (default 4,5,6,7), PORT (default 29611), HCCL_DEBUG etc. pass through to HCCL."""
import os, sys, time, ctypes, torch, torch.distributed as dist, torch.multiprocessing as mp

PREFIX = "/root/zenghua/qwen3-transfer/worktree/build/prefix/lib"
UID_BYTES = int(os.environ.get("UID_BYTES", "128"))
GPUS = [int(x) for x in os.environ.get("GPUS", "4,5,6,7").split(",")]
PORT = int(os.environ.get("PORT", "29611"))


class Uid(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_char * UID_BYTES)]


def worker(rank, world, port):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    lib = ctypes.CDLL(f"{PREFIX}/libinfiniccl.so")
    uid = Uid()
    if rank == 0:
        assert lib.infinicclGetUniqueId(ctypes.byref(uid)) == 0
    t = torch.tensor(list(uid.internal), dtype=torch.uint8, device="cuda")
    dist.broadcast(t, src=0); torch.cuda.synchronize()
    uid = Uid.from_buffer_copy(bytes(t.cpu().tolist()))
    comm = ctypes.c_void_p()
    rc = lib.infinicclCommInitRank(ctypes.byref(comm), world, uid, rank)
    assert rc == 0, f"infinicclCommInitRank rc={rc}"

    def bench(fn, iters=200):
        for _ in range(20): fn()
        torch.cuda.synchronize(); dist.barrier(); t0 = time.perf_counter()
        for _ in range(iters): fn()
        torch.cuda.synchronize(); return (time.perf_counter() - t0) / iters * 1e6

    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if rank == 0:
        print(f"torch {torch.__version__} devices {[torch.cuda.get_device_name(i) for i in GPUS[:1]]} hccl comm ok; infiniccl comm ok", flush=True)
        print(f"{'elems':>8s} {'size':>8s} {'hccl(torch) us':>15s} {'infiniccl us':>13s}")
    for n in (2048, 8192, 32768, 262144, 2097152):
        x = torch.ones(n, dtype=torch.bfloat16, device="cuda"); y = torch.empty_like(x)
        us_h = bench(lambda: dist.all_reduce(x))
        us_c = bench(lambda: lib.infinicclAllReduce(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(y.data_ptr()),
                                                     ctypes.c_size_t(n), 9, 0, comm, stream))
        if rank == 0: print(f"{n:8d} {n*2/1024:6.0f}KB {us_h:15.1f} {us_c:13.1f}", flush=True)
    dist.barrier(); dist.destroy_process_group()
    if rank == 0: print("BENCH DONE", flush=True)


if __name__ == "__main__":
    mp.spawn(worker, args=(4, PORT), nprocs=4, join=True)
