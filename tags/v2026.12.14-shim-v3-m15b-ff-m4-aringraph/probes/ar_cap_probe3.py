import os, json, datetime, multiprocessing as mp

def worker(rank, port, conn):
    import torch as t
    import torch.distributed as td
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = str(port)
    card = rank
    t.cuda.set_device(card)
    td.init_process_group(backend="nccl", world_size=4, rank=rank,
                          timeout=datetime.timedelta(seconds=120))
    t.cuda.set_device(card)
    side = t.cuda.Stream(device=card)
    warm = t.ones(4096, dtype=t.bfloat16, device=f"cuda:{card}")
    with t.cuda.stream(side):
        td.all_reduce(warm)
    t.cuda.current_stream().wait_stream(side)
    t.cuda.synchronize(card)
    # capture 36 chained graphs, each: fill(rank+1) + AR  (distinct buffers)
    bufs = [t.zeros(4096, dtype=t.bfloat16, device=f"cuda:{card}") for _ in range(36)]
    graphs = []
    pool = t.cuda.graph_pool_handle()
    with t.cuda.stream(side):
        for i in range(36):
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=pool, stream=side):
                bufs[i].fill_(float(rank + 1))
                td.all_reduce(bufs[i])
            graphs.append(g)
    t.cuda.synchronize(card)
    # replay the chain, verify each buffer
    bad = 0
    for i, g in enumerate(graphs):
        bufs[i].zero_(); t.cuda.synchronize(card)
        g.replay(); t.cuda.synchronize(card)
        s = float(bufs[i].float().sum())
        if abs(s - 40960.0) > 1.0:
            bad += 1
            if bad <= 3:
                conn.send(("bad", {"rank": rank, "i": i, "sum": s}))
    conn.send(("replayed", {"rank": rank, "bad": bad, "of": 36}))
    # eager ARs AFTER the graph replays — is the communicator still sane?
    x = t.full((4096,), float(rank + 1), dtype=t.bfloat16, device=f"cuda:{card}")
    ok = True
    for k in range(5):
        td.all_reduce(x)
        t.cuda.synchronize(card)
        if abs(float(x.float().sum()) - 40960.0 * (k + 1)) > 4096.0:
            ok = False
            break
    conn.send(("eager_after", {"rank": rank, "ok": ok}))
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
        p.join(240)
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
