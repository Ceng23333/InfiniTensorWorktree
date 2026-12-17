#!/usr/bin/env python3
"""AR diagnostic probe (shim-wall lever scouting, iter8).

Measures on 2x qy (TP2 layout):
  A. torch.distributed NCCL all_reduce latency at decode shapes
     (env-selectable NCCL_ALGO/NCCL_PROTO) - eager + captured.
  B. pure-torch P2P copy+add 2-rank AR - eager + captured.
  C. p2p accessibility check.
Run with: python3 ar_probe.py <rank>  (2 procs, torchrun-free manual spawn)
Outputs JSON per rank to /fx/ar_probe.result.json
"""
import json, os, sys, time
import torch
import torch.distributed as td

RANK = int(sys.argv[1])
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29517")
dev = torch.device(f"cuda:{RANK}")
torch.cuda.set_device(dev)
td.init_process_group("nccl", rank=RANK, world_size=2)
g = td.group.WORLD

out = {"rank": RANK, "nccl_version": torch.cuda.nccl.version()}
# C. p2p access
try:
    torch.cuda.ipc_init()
    out["p2p_can_access"] = torch.cuda.can_device_access_peer(0, 1)
except Exception as e:
    out["p2p_err"] = str(e)

def bench(fn, iters=200, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    s = torch.cuda.Event(True); e = torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize(dev)
    return s.elapsed_time(e) / iters * 1000.0  # us

SHAPES = [(1, 4096), (4, 4096), (1, 8192), (4, 8192)]
res_nccl = {}
for shape in SHAPES:
    t = torch.ones(shape, dtype=torch.bfloat16, device=dev)
    res_nccl[f"{'x'.join(map(str,shape))}_eager_us"] = bench(lambda: td.all_reduce(t, group=g))
    # captured
    static = torch.ones(shape, dtype=torch.bfloat16, device=dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        td.all_reduce(static, group=g)
    def replay():
        static.fill_(1.0)
        graph.replay()
    res_nccl[f"{'x'.join(map(str,shape))}_captured_us"] = bench(replay)
out["nccl_ar"] = res_nccl

# B. P2P copy+add AR: t0 on dev0, t1 on dev1.
# rank0: peer1 = t1.to(0); t0 += peer1; then push t0 to dev1 (copy)
# rank1: recv t0c = t0.to(1) after rank0's first stage... need ordering: do both directions.
# Simple correct scheme for 2 ranks:
#   send = t.clone(); peer = torch.empty_like(t, device=other)  -- cross-dev
#   Use: buf_peer = torch.empty_like(t).to(other) pre-allocated per rank pair.
# rank0: t_peer1.copy_(t, non_blocking=True) (push to dev1 scratch1)
# rank1: t_peer0.copy_(t) (push to dev0 scratch0)
# then rank0: t += scratch0 ; rank1: t += scratch1  -> both sums. correct AR.
res_p2p = {}
try:
    scratch_peer = torch.zeros(SHAPES[-1], dtype=torch.bfloat16, device=dev)  # written by peer
    # pre-create per shape
    scratches = {}
    for shape in SHAPES:
        scratches[shape] = torch.zeros(shape, dtype=torch.bfloat16, device=dev)
    td.barrier(g)
    for shape in SHAPES:
        t = torch.ones(shape, dtype=torch.bfloat16, device=dev)
        sc = scratches[shape]
        def p2p_ar():
            sc.copy_(t, non_blocking=True)   # my value -> peer's scratch (peer does same)
            td.barrier(g)
            t.add_(sc)
        res_p2p[f"{'x'.join(map(str,shape))}_eager_us"] = bench(p2p_ar)
        # captured: barrier not capturable; replace with ordering by stream deps only.
        # For capture, rely on same-stream ordering: copy_(t) then add_(sc) 鈥?peer copy
        # races unless synchronized; on single device stream, sc.copy_ from remote dev
        # and peer's write to my sc need cross-rank sync 鈥?NOT capture-safe without
        # a capturable barrier. Measure capture anyway to document the hazard.
        t2 = torch.ones(shape, dtype=torch.bfloat16, device=dev)
        g2 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g2):
                sc.copy_(t2, non_blocking=True)
                t2.add_(sc)
            def replay_p2p():
                t2.fill_(1.0)
                g2.replay()
            res_p2p[f"{'x'.join(map(str,shape))}_captured_us"] = bench(replay_p2p)
            # correctness (racy scheme may still be right on same-stream d2d ordering)
            res_p2p["captured_value_after"] = float(t2[0][0])
        except Exception as e:
            res_p2p[f"{'x'.join(map(str,shape))}_capture_err"] = str(e)[:120]
except Exception as e:
    res_p2p["err"] = str(e)[:200]
out["p2p_ar"] = res_p2p

with open(f"/fx/ar_probe.r{RANK}.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
td.destroy_process_group()

