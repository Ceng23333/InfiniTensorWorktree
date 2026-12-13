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
    gpg = td.new_group(ranks=[0, 1, 2, 3], backend="nccl")   # dedicated captured PG
    side = t.cuda.Stream(device=card)
    w1 = t.ones(4096, dtype=t.bfloat16, device=f"cuda:{card}")
    w2 = t.full((4096,), 2.0, dtype=t.bfloat16, device=f"cuda:{card}")
    with t.cuda.stream(side):
        td.all_reduce(w1)          # warm default
        td.all_reduce(w2, group=gpg)  # warm the captured PG
    t.cuda.current_stream().wait_stream(side)
    t.cuda.synchronize(card)
    bufs = [t.zeros(4096, dtype=t.bfloat16, device=f"cuda:{card}") for _ in range(36)]
    graphs = []
    pool = t.cuda.graph_pool_handle()
    with t.cuda.stream(side):
        for i in range(36):
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=pool, stream=side):
                bufs[i].fill_(float(rank + 1))
                td.all_reduce(bufs[i], group=gpg)
            graphs.append(g)
    t.cuda.synchronize(card)
    bad = 0
    for i, g in enumerate(graphs):
        bufs[i].zero_(); t.cuda.synchronize(card)
        g.replay(); t.cuda.synchronize(card)
        if abs(float(bufs[i].float().sum()) - 40960.0) > 1.0:
            bad += 1
    conn.send(("replayed", {"rank": rank, "bad": bad, "of": 36}))
    # eager ARs on the DEFAULT pg — correct exponential expectation
    x = t.full((4096,), float(rank + 1), dtype=t.bfloat16, device=f"cuda:{card}")
    ok = True
    for k in range(1, 5):
        td.all_reduce(x)
        t.cuda.synchronize(card)
        exp = 40960.0 * (4 ** (k - 1))
        got = float(x.float().sum())
        if abs(got - exp) > max(4096.0, exp * 1e-2):
            ok = False
            conn.send(("eager_bad", {"rank": rank, "k": k, "got": got, "exp": exp}))
            break
    conn.send(("eager_after", {"rank": rank, "ok": ok}))
    # INTERLEAVE: graph replay (gpg) + eager (default) mixed
    bufs[5].zero_(); t.cuda.synchronize(card)
    graphs[5].replay(); t.cuda.synchronize(card)
    y = t.full((4096,), float(rank + 1), dtype=t.bfloat16, device=f"cuda:{card}")
    td.all_reduce(y); t.cuda.synchronize(card)
    mixed_ok = (abs(float(bufs[5].float().sum()) - 40960.0) < 1.0
                and abs(float(y.float().sum()) - 40960.0) < 1.0)
    conn.send(("mixed", {"rank": rank, "ok": mixed_ok}))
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
