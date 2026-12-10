#!/usr/bin/env python
"""M9-TP4 Stage 3b — per-rank SUBPROCESS captured decoder worker
(m9_parallel adapter edition).

All TP decisions come from M9ParallelConfig.from_env():
  M9_TP=4  M9_DEVICES=4,5,6,7  M9_RANK=r  M9_MODE=subprocess
  M9_GRAN=full  M9_UID_FILE=<dir>/uid  M9_BARRIER_DIR=<dir>  MODEL_DIR=...

Bootstrap (adapter CclCollective.bootstrap_subprocess): rank0 writes the
uid blob (fsync); all ranks wait for it, SetDevice via the F-M9-10 mangled
symbol, CommInitRank. F-M9-16: cross-process HCCL bootstrap REQUIRES
HCCL_SOCKET_IFNAME set to an interface NAME (default eth0, override
M9_HCCL_IFNAME) — IP/hostname values fail rc=2 ("Connect to 0.0.0.0").

Lockstep: per-step token files <barrier_dir>/tok.<i> published by rank 0
after its AllGather (the collective rendezvous orders the ranks).
"""
import argparse
import json
import os
import sys
import time
import traceback

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))

EOS = (151645, 151643)


def log(*a):
    print("[tp4sub r%s]" % os.environ.get("M9_RANK", "?"), *a, flush=True)


def wait_file(path, timeout=180):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > timeout:
            raise RuntimeError("timeout waiting for " + path)
        time.sleep(0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_DIR",
                                                      "/private/zenghua/Qwen3-8B"))
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from m9_parallel import M9ParallelConfig, CclCollective, GuestCollective
    import m9ccl  # noqa: F401  (fallback transport; unused on guest-pybind)
    # F-M9-16: interface NAME before any CCL init
    os.environ.setdefault(
        "HCCL_SOCKET_IFNAME", os.environ.get("M9_HCCL_IFNAME", "eth0"))

    cfg = M9ParallelConfig.from_env()
    r, card = cfg.rank, cfg.devices[cfg.rank]
    d = cfg.barrier_dir
    res = {"rank": r, "card": card, "cfg": json.loads(cfg.to_json())}

    # F-M9-10: native runtime device FIRST, before any torch CUDA init
    CclCollective._set_device(card)
    import torch
    torch.cuda.set_device(card)

    col = cfg.collective()          # backend per M9_CCL (guest-pybind default)
    uid_path = cfg.uid_file
    from m9_parallel import M9ParallelError
    try:
        if isinstance(col, GuestCollective):
            # guest pybind transport: uid file + C++ setDevice/CommInitRank
            if r == 0:
                uid = col._mod().get_unique_id(card)
                with open(uid_path, "wb") as f:
                    f.write(uid)
                    f.flush()
                    os.fsync(f.fileno())
                log("uid written (%d bytes)" % len(uid))
            else:
                wait_file(uid_path)
            col.bootstrap_subprocess()
            comm = col.comm
            log("CommInitRank OK (guest-pybind)")
        else:
            # ctypes-ccl fallback transport
            import m9ccl
            ccl = m9ccl.CCL()
            col.ccl = ccl
            if r == 0:
                uid = ccl.get_unique_id()
                blob = ctypes.string_at(uid.internal, m9ccl.UNIQUE_ID_BYTES)
                with open(uid_path, "wb") as f:
                    f.write(blob)
                    f.flush()
                    os.fsync(f.fileno())
                log("uid written (%d bytes)" % len(blob))
            else:
                wait_file(uid_path)
            col.bootstrap_subprocess()
            comm = col.comm
            log("CommInitRank OK (ctypes)")
        res["comm_init_rc"] = 0
    except M9ParallelError as e:
        res["comm_init"] = str(e)
        res["comm_init_rc"] = -1
        json.dump(res, open(args.out, "w"), indent=1)
        log("bootstrap FAILED:", e)
        sys.exit(2)
    # pre-sync discipline (HCCL NULL-stream is host-sync but not
    # torch-stream ordered — F-M8-P1-8 analog)
    dev = card

    def ar(t):
        torch.cuda.synchronize(dev)
        return col.allreduce(t)

    def ag(t):
        torch.cuda.synchronize(dev)
        return col.allgather(t)

    from m9_tp4_captured import CapturedTP4
    m = CapturedTP4(r, args.model, None, None, cfg=cfg)
    # route the model's collectives through the adapter seam
    m._ar = ar
    m._ag = ag
    m._allreduce = ar      # forward() (eager path) uses these
    m._allgather = ag
    # ic-stream sync: the captured graphs write on the ic stream; collectives
    # and torch reads must wait for them (F-M8-P1-8, single-device process)
    from infinicore import context as _ctx
    _ctx.set_device('mars:%d' % card)
    m._ic_sync = _ctx.sync_stream
    m.build_graphs()  # random-input validation + per-graph eager fallback
    res["val_gran"] = m.gran
    res["mem_gb"] = m.mem_gb
    torch.cuda.synchronize(dev)

    # timed collectives for the per-step breakdown
    tstat = {"ar_ms": 0.0, "ag_ms": 0.0}
    _ar0, _ag0 = m._ar, m._ag

    def ar_t(t):
        t0 = time.perf_counter()
        o = _ar0(t)
        tstat["ar_ms"] += (time.perf_counter() - t0) * 1000
        return o

    def ag_t(t):
        t0 = time.perf_counter()
        o = _ag0(t)
        tstat["ag_ms"] += (time.perf_counter() - t0) * 1000
        return o
    m._ar = ar_t
    m._ag = ag_t

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(args.prompt, return_tensors="pt").input_ids[0].tolist()

    def pub(i, tok_id):
        # atomic publish via rename (F-M9-19: readers may poll between
        # create and write otherwise)
        if r == 0:
            tmp = os.path.join(d, "tok.tmp.%d" % i)
            with open(tmp, "w") as f:
                f.write(str(tok_id))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, os.path.join(d, "tok.%d" % i))

    def get(i):
        p = os.path.join(d, "tok.%d" % i)
        wait_file(p)
        while True:
            with open(p) as f:
                s = f.read().strip()
            if s:
                return int(s)
            time.sleep(0.01)

    # ---- phase 1: eager reference (gate-a baseline) ----
    logits, caches = m.prefill(ids)
    vote = int(logits[-1].float().argmax())
    pub(0, vote)
    eager_tokens = [vote] if r == 0 else []
    t0 = time.perf_counter()
    for i in range(1, args.max_new):
        t = get(i - 1)
        if t in EOS:
            break
        logits = m.forward([t], caches)
        vote = int(logits[-1].float().argmax())
        pub(i, vote)
        if r == 0:
            eager_tokens.append(vote)
    eager_s = time.perf_counter() - t0
    if r == 0:
        res["eager_tokens"] = eager_tokens
        res["eager_ms_tok"] = eager_s * 1000 / max(len(eager_tokens), 1)
        log("eager:", eager_tokens, "%.1f ms/tok" % res["eager_ms_tok"])

    # ---- phase 2: captured decode ----
    s = m.seed_cache(caches)
    cap_tokens = [get(0)]
    margins = []
    step_ms = []
    ar0, ag0 = tstat["ar_ms"], tstat["ag_ms"]
    for i in range(1, args.max_new):
        t = get(i - 1)
        if t in EOS:
            break
        torch.cuda.synchronize(dev)
        ts = time.perf_counter()
        lg = m.decode_step(t, s)
        step_ms.append((time.perf_counter() - ts) * 1000)
        vote = int(lg[0].float().argmax())
        top2 = torch.topk(lg[0].float(), 2)
        pub(i, vote)
        if r == 0:
            cap_tokens.append(vote)
            margins.append((top2.values[0] - top2.values[1]).item())
        s += 1
    res["cap_tokens"] = cap_tokens if r == 0 else []
    if r == 0:
        res["cap_margins"] = margins
        res["cap_ms_tok"] = (sum(step_ms) / len(step_ms)) if step_ms else None
        res["step_ms_first"] = step_ms[0] if step_ms else None
        res["step_ms_last"] = step_ms[-1] if step_ms else None
        log("captured:", cap_tokens, "| %.1f ms/step (first %.1f last %.1f)"
            % (res["cap_ms_tok"], res["step_ms_first"], res["step_ms_last"]))
    res["ar_ms_captured"] = tstat["ar_ms"] - ar0
    res["ag_ms_captured"] = tstat["ag_ms"] - ag0

    # teardown BEFORE exit (Stage-1 hang signature)
    if isinstance(col, GuestCollective):
        col._mod().comm_destroy(comm)
    else:
        ccl.comm_destroy(comm)
    try:
        pass  # no global finalize on guest-pybind (comm already destroyed)
    except Exception:
        pass
    json.dump(res, open(args.out, "w"), indent=1, default=str)
    log("done ->", args.out)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(3)
