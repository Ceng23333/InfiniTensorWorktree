import os, json, datetime, multiprocessing as mp
W = "/private/zenghua/worktrees-xstream-20261207"
S = f"{W}/shim-v3"; QREPO = f"{W}/InfiniTensorWorktree-qwen3-235b"; IL = f"{QREPO}/InfiniLM"

def worker(rank, port, conn):
    import torch as t
    import torch.distributed as td
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = str(port)
    card = rank
    t.cuda.set_device(card)
    td.init_process_group(backend="nccl", world_size=4, rank=rank,
                          timeout=datetime.timedelta(seconds=120))
    t.cuda.set_device(card)
    x = t.ones(4096, dtype=t.bfloat16, device=f"cuda:{card}") * (rank + 1)
    side = t.cuda.Stream(device=card)
    # warm the AR on the side stream
    with t.cuda.stream(side):
        td.all_reduce(x)
    t.cuda.current_stream().wait_stream(side)
    t.cuda.synchronize(card)
    g = t.cuda.CUDAGraph()
    buf = t.full((4096,), 0.0, dtype=t.bfloat16, device=f"cuda:{card}")
    with t.cuda.stream(side):
        buf.fill_(float(rank + 1))
        td.all_reduce(buf)          # INSIDE the capture, side stream
    with t.cuda.graph(g, stream=side):
        buf.fill_(float(rank + 1))
        td.all_reduce(buf)          # the captured AR
    t.cuda.synchronize(card)
    # replay #1: buf starts fresh
    buf.zero_(); t.cuda.synchronize(card)
    g.replay(); t.cuda.synchronize(card)
    s1 = float(buf.float().sum())
    # replay #2 with DIFFERENT input values (buf content changed between replays:
    # fill_ is CAPTURED inside the graph, so we cannot change inputs that way —
    # instead mutate buf AFTER replay through an un-captured op? buf is the
    # in/out of the graph. To test EXECUTION: compare against the known correct
    # sum 1+2+3+4 = 10 * 4096 = 40960. If the AR executed, s1 == 40960.
    conn.send(("r1", {"rank": rank, "sum": s1, "expected": 40960.0,
                      "executed": abs(s1 - 40960.0) < 1.0}))
    # replay determinism: second replay
    g.replay(); t.cuda.synchronize(card)
    s2 = float(buf.float().sum())
    conn.send(("r2", {"rank": rank, "sum": s2,
                      "stable": abs(s2 - s1) < 1.0}))
    conn.send(("done", rank))

def main():
    ctx = mp.get_context("spawn")
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    pcs, ps = [], []
    for r in range(4):
        pc, cc = ctx.Pipe(duplex=True)
        p = ctx.Process(target=worker, args=(r, port, cc), daemon=True)
        p.start(); pcs.append(pc); ps.append(p)
    for p in ps:
        p.join(180)
    for r in range(4):
        while pcs[r].poll(2):
            try:
                m = pcs[r].recv()
                print(f"rank {r}: {json.dumps(m)}", flush=True)
            except Exception:
                break
        print(f"rank {r} exitcode={ps[r].exitcode}", flush=True)

if __name__ == "__main__":
    main()
