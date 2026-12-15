#!/usr/bin/env python
"""cp-tp4 campaign runner -- derivative of tests/m9_tp4_captured_runner.py
(canonical TP4 captured harness, published in tag
v2026.12.10-shim-v3-m9-cpresume) with CAMPAIGN INSTRUMENTATION ONLY.

The measured system is unchanged: vendored_vllm/m9_tp4_captured.py::CapturedTP4
(thread per rank on cards 4-7, per-rank torch CUDA graphs gA/gB/gC, eager
ctypes infiniccl AllReduce/AllGather between the replays).

Added vs canonical (instrumentation only, no behaviour change):
  * per-rank decode-step walls, captured AND eager -> cap_step_ms / eager_step_ms
  * graphs-live counts per rank (after the random-input validation fallback)
  * M9TP4_TIMING=1: per-rank sub-phase timers (PROFILED / diagnostic runs only;
    never used for gates)
  * --skip-hf, --label; hung-rank-thread guard; source fingerprints

Usage:
  $PY tests/m9tp4_runner.py --model /private/zenghua/Qwen3-8B [--max-new 32]
        [--prompt "..."] --json out.json [--skip-hf] [--label name]
"""
import argparse
import hashlib
import inspect
import json
import os
import sys
import threading
import time
import traceback

WORKTREE = os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "tests"))
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))

OUT = os.path.join(WORKTREE, "artifacts", "m9")
EOS = (151645, 151643)
NR = 4
DEV_BASE = 4


def log(*a):
    print("[tp4camp]", *a, flush=True)


def _md5(path):
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except OSError:
        return None


def _p50(v):
    s = sorted(v)
    return s[len(s) // 2] if s else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/private/zenghua/Qwen3-8B")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--json", default=None)
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--skip-eager", action="store_true",
                    help="diagnostic runs only: skip the TP4-eager reference")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    TIMING = os.environ.get("M9TP4_TIMING", "0") == "1"

    res = {"stage": "tp4_captured_campaign", "label": args.label,
           "model": args.model, "prompt": args.prompt,
           "max_new": args.max_new, "devs": [4, 5, 6, 7],
           "gran": os.environ.get("M9CAP4_GRAN", "full"), "timing": TIMING}

    import torch
    import m9ccl
    from m9_tp4_model import TP4Rank, DEV_BASE, NR, LIBIRT
    from m9_tp4_captured import CapturedTP4
    import m9_tp4_captured as _capmod
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # ---- source fingerprints (which code is actually measured) ----
    src = {
        "captured_module_file": inspect.getfile(CapturedTP4),
        "model_module_file": inspect.getfile(TP4Rank),
        "md5": {
            "vendored_vllm/m9_tp4_captured.py": _md5(os.path.join(
                WORKTREE, "vendored_vllm", "m9_tp4_captured.py")),
            "vendored_vllm/m9_tp4_model.py": _md5(os.path.join(
                WORKTREE, "vendored_vllm", "m9_tp4_model.py")),
            "tests/m9ccl.py": _md5(os.path.join(WORKTREE, "tests", "m9ccl.py")),
            "tests/m9tp4_runner.py": _md5(os.path.join(
                WORKTREE, "tests", "m9tp4_runner.py")),
            "tests/m9_tp4_captured_runner.py": _md5(os.path.join(
                WORKTREE, "tests", "m9_tp4_captured_runner.py")),
        },
        "torch": torch.__version__,
    }
    res["src"] = src
    log("measured module:", src["captured_module_file"],
        "md5", src["md5"]["vendored_vllm/m9_tp4_captured.py"])

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(args.prompt, return_tensors="pt").input_ids[0].tolist()
    res["prompt_ids"] = ids

    # ---- native HF reference on card 4 (documented near-tie class) ----
    if not args.skip_hf:
        log("loading HF reference on card 4 ...")
        torch.cuda.set_device(DEV_BASE)
        ref = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16,
            attn_implementation="eager").cuda(DEV_BASE).eval()
        with torch.no_grad():
            gen = ref.generate(input_ids=torch.tensor([ids]).cuda(DEV_BASE),
                               max_new_tokens=args.max_new, do_sample=False,
                               num_beams=1, output_scores=True,
                               return_dict_in_generate=True)
        ref_tokens = gen.sequences[0].tolist()[len(ids):]
        del ref
        torch.cuda.empty_cache()
        torch.cuda.synchronize(DEV_BASE)
        log("HF ref tokens:", ref_tokens)
        res["ref_tokens"] = ref_tokens

    # ---- comms (identical to canonical) ----
    ccl = m9ccl.CCL()
    import ctypes as _ct
    rt_set = _ct.CDLL(LIBIRT)._ZN6infini2rt7runtime9SetDeviceEi
    rt_set.argtypes = [_ct.c_int]
    rt_set(DEV_BASE)
    uid = ccl.get_unique_id()
    comms = [None] * NR
    errs = [None] * NR

    def init_rank(r):
        try:
            assert rt_set(DEV_BASE + r) == 0
            torch.cuda.set_device(DEV_BASE + r)
            comms[r], rc = ccl.comm_init_rank(NR, uid, r)
            if rc:
                errs[r] = m9ccl.str_result(rc)
        except Exception as e:  # noqa: BLE001
            errs[r] = repr(e)

    ths = [threading.Thread(target=init_rank, args=(r,)) for r in range(NR)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if any(errs):
        log("comm init FAILED:", errs)
        res.update(ok=False, errs=[str(e) for e in errs])
        save(res, args.json)
        sys.exit(2)

    # ---- load per rank + build graphs (identical to canonical) ----
    models = [None] * NR
    lerrs = [None] * NR
    barrier = threading.Barrier(NR)

    def load_rank(r):
        try:
            models[r] = CapturedTP4(r, args.model, ccl, comms[r])
            torch.cuda.synchronize(DEV_BASE + r)
        except Exception:
            lerrs[r] = traceback.format_exc()

    ths = [threading.Thread(target=load_rank, args=(r,)) for r in range(NR)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join(1200)
    if any(lerrs):
        for e in lerrs:
            if e:
                print(e)
        res.update(ok=False, load_errors=[e[:2000] for e in lerrs if e])
        save(res, args.json)
        sys.exit(2)
    # F-M9-13: capture state is process-wide -> SERIALIZED across ranks
    tc0 = time.perf_counter()
    for r in range(NR):
        try:
            models[r].build_graphs()
        except Exception:
            lerrs[r] = traceback.format_exc()
    if any(lerrs):
        for e in lerrs:
            if e:
                print(e)
        res.update(ok=False, capture_errors=[e[:2000] for e in lerrs if e])
        save(res, args.json)
        sys.exit(2)
    res["load_s"] = tc0 - t0
    res["capture_s"] = time.perf_counter() - tc0
    # graphs that survived the random-input validation, per rank [gA, gB, gC]
    res["graphs_live"] = [
        [sum(g is not None for g in m.gA), sum(g is not None for g in m.gB),
         int(m.gC is not None)] for m in models]
    log("graphs live per rank (gA/gB/gC):", res["graphs_live"],
        "| load %.1fs capture %.1fs" % (res["load_s"], res["capture_s"]))

    # ---- optional sub-phase timers (diagnostic only) ------------------
    PHASES = ("gA_replay", "gB_replay", "gC_replay", "fn_a_eager", "fn_b_eager",
              "fn_c_eager", "attn_eager", "ar_sync", "ar_call", "ag_sync",
              "ag_call")
    stats = [{k: 0.0 for k in PHASES} for _ in range(NR)]
    phase_cum = [[] for _ in range(NR)]      # per-step cumulative snapshots
    # M9TP4_PIN: "0" none (default, canonical harness behaviour) | "1" each rank
    # thread on its GPU's NUMA node | "same" all rank threads on DEV_BASE's node
    PIN = os.environ.get("M9TP4_PIN", "0")

    def pin_dev(r):
        return DEV_BASE if PIN == "same" else DEV_BASE + r

    def pin_to_gpu_numa(dev):
        """M9TP4_PIN=1: bind the CALLING thread to the GPU's NUMA-local
        cpulist (noise control for the observe; harness semantics unchanged)."""
        try:
            import re
            import subprocess
            out = subprocess.run(["ht-smi"], capture_output=True, text=True,
                                 timeout=30).stdout
            bus = None
            for m in re.finditer(
                    r"\|\s*(\d+)\s+[^|]+\|\s*(\d+)\s+[^|]+\|\s*"
                    r"([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9])",
                    out):
                if int(m.group(2)) == dev:
                    bus = m.group(3).lower()
                    break
            if bus is None:
                return None
            cpulist = open("/sys/bus/pci/devices/%s/local_cpulist" % bus
                           ).read().strip()
            cpus = set()
            for part in cpulist.split(","):
                a, _, b = part.partition("-")
                cpus.update(range(int(a), int(b or a) + 1))
            os.sched_setaffinity(0, sorted(cpus))
            return cpulist
        except Exception:
            return None

    def install_timing(m, st):
        class _G(object):
            __slots__ = ("g", "k")

            def __init__(self, g, k):
                self.g, self.k = g, k

            def replay(self):
                t = time.perf_counter()
                self.g.replay()
                st[self.k] += time.perf_counter() - t

        def wrap(fn, k):
            def w(*a):
                t = time.perf_counter()
                r = fn(*a)
                st[k] += time.perf_counter() - t
                return r
            return w

        m.gA = [_G(g, "gA_replay") if g is not None else None for g in m.gA]
        m.gB = [_G(g, "gB_replay") if g is not None else None for g in m.gB]
        if m.gC is not None:
            m.gC = _G(m.gC, "gC_replay")
        m._fn_a = wrap(m._fn_a, "fn_a_eager")
        m._fn_b = wrap(m._fn_b, "fn_b_eager")
        m._fn_c = wrap(m._fn_c, "fn_c_eager")
        m._attn_eager = wrap(m._attn_eager, "attn_eager")
        DT, OPS = _capmod.DT_BF16, _capmod.OP_SUM

        def ar(t):
            t0 = time.perf_counter()
            torch.cuda.synchronize(m.dev)
            t1 = time.perf_counter()
            rc = m.ccl.allreduce(t.data_ptr(), t.data_ptr(), t.numel(),
                                 DT, OPS, m.comm, None)
            st["ar_sync"] += t1 - t0
            st["ar_call"] += time.perf_counter() - t1
            if rc:
                raise RuntimeError("AllReduce: " + m9ccl.str_result(rc))
            return t

        def ag(t):
            t0 = time.perf_counter()
            torch.cuda.synchronize(m.dev)
            t1 = time.perf_counter()
            out = torch.empty(m.nr * t.numel(), dtype=t.dtype,
                              device=t.device)
            rc = m.ccl.allgather(t.data_ptr(), out.data_ptr(), t.numel(),
                                 DT, m.comm, None)
            st["ag_sync"] += t1 - t0
            st["ag_call"] += time.perf_counter() - t1
            if rc:
                raise RuntimeError("AllGather: " + m9ccl.str_result(rc))
            return out

        m._ar, m._ag = ar, ag

    if TIMING:
        for r in range(NR):
            install_timing(models[r], stats[r])

    def join_all(ths, timeout):
        for t in ths:
            t.join(timeout)
        return [t.is_alive() for t in ths]

    def thread_cpu():
        """(on_cpu_ns, rq_wait_ns, utime_ms, stime_ms) of the CALLING thread
        (diagnostic: separates on-CPU work from off-CPU waits)."""
        tid = threading.get_native_id()
        try:
            a, b, _ = open("/proc/self/task/%d/schedstat" % tid).read().split()
            f = open("/proc/self/task/%d/stat" % tid).read().rsplit(")", 1)[1].split()
            return int(a), int(b), int(f[11]) * 10.0, int(f[12]) * 10.0
        except Exception:
            return 0, 0, 0.0, 0.0

    def cpu_delta(c0, c1, wall_ms):
        return {"wall_ms": round(wall_ms, 1),
                "on_cpu_ms": round((c1[0] - c0[0]) / 1e6, 1),
                "rq_wait_ms": round((c1[1] - c0[1]) / 1e6, 1),
                "utime_ms": round(c1[2] - c0[2], 1),
                "stime_ms": round(c1[3] - c0[3], 1),
                "off_cpu_ms": round(wall_ms - (c1[0] - c0[0]) / 1e6, 1)}

    # native thread ids + epoch-ns phase bounds (hcTracer window correlation)
    res["main_tid"] = threading.get_native_id()
    tids_e, tids_c = [None] * NR, [None] * NR
    pins_e, pins_c = [None] * NR, [None] * NR

    # ---- TP4-EAGER reference stream (parity baseline) ----
    eager_tokens = []
    eager_step_ms = [[] for _ in range(NR)]
    errs = [None] * NR
    state = {"token": None}

    def eager_rank(r):
        m = models[r]
        try:
            tids_e[r] = threading.get_native_id()
            if PIN != "0":
                pins_e[r] = pin_to_gpu_numa(pin_dev(r))
            logits, caches = m.prefill(ids)
            for step in range(args.max_new):
                vote = int(logits[-1].float().argmax())
                if r == 0:
                    state["token"] = vote
                    eager_tokens.append(vote)
                barrier.wait()
                t = state["token"]
                if t in EOS:
                    break
                ts = time.perf_counter()
                logits = m.forward([t], caches)
                eager_step_ms[r].append((time.perf_counter() - ts) * 1000.0)
        except Exception:
            errs[r] = traceback.format_exc()

    if args.skip_eager:
        log("TP4-EAGER reference SKIPPED (--skip-eager: diagnostic run only)")
        eager_s = 0.0
    else:
        t0 = time.perf_counter()
        e0 = time.time_ns()
        ths = [threading.Thread(target=eager_rank, args=(r,)) for r in range(NR)]
        for t in ths:
            t.start()
        alive = join_all(ths, 900)
        eager_s = time.perf_counter() - t0
        e1 = time.time_ns()
        res.update(eager_tid=tids_e, eager_t0_ns=e0, eager_t1_ns=e1)
        if any(errs) or any(alive):
            for e in errs:
                if e:
                    print(e)
            res.update(ok=False, eager_errors=[e[:1500] for e in errs if e],
                       eager_hung=alive)
            save(res, args.json)
            sys.exit(2)
        log("TP4-eager tokens:", eager_tokens,
            "(%.1f ms/tok)" % (eager_s * 1000 / max(len(eager_tokens), 1)))
        res["eager_tokens"] = eager_tokens
        res["eager_ms_tok"] = eager_s * 1000 / max(len(eager_tokens), 1)
        res["eager_step_ms"] = eager_step_ms

    # ---- CAPTURED decode ----
    cap_tokens = []
    cap_step_ms = [[] for _ in range(NR)]
    cpu_c = [None] * NR
    votes = {r: [] for r in range(NR)}
    errs = [None] * NR
    cap_margins = []
    state = {"token": None}

    def cap_rank(r):
        m = models[r]
        try:
            tids_c[r] = threading.get_native_id()
            if PIN != "0":
                pins_c[r] = pin_to_gpu_numa(pin_dev(r))
            logits, caches = m.prefill(ids)
            s = m.seed_cache(caches)
            vote = int(logits[-1].float().argmax())
            if r == 0:
                cap_tokens.append(vote)
                state["token"] = vote
            barrier.wait()
            c0, w0 = thread_cpu(), time.perf_counter()
            for step in range(args.max_new - 1):
                ts = time.perf_counter()
                lg = m.decode_step(state["token"], s)
                cap_step_ms[r].append((time.perf_counter() - ts) * 1000.0)
                if TIMING:
                    phase_cum[r].append(dict(stats[r]))
                vote = int(lg[0].float().argmax())
                votes[r].append(vote)
                if r == 0:
                    top2 = torch.topk(lg[0].float(), 2)
                    cap_margins.append(
                        (top2.values[0] - top2.values[1]).item())
                    state["token"] = vote
                    cap_tokens.append(vote)
                barrier.wait()
                s += 1
                if state["token"] in EOS:
                    break
            cpu_c[r] = cpu_delta(c0, thread_cpu(),
                                 (time.perf_counter() - w0) * 1000.0)
        except Exception:
            errs[r] = traceback.format_exc()

    t0 = time.perf_counter()
    c0 = time.time_ns()
    ths = [threading.Thread(target=cap_rank, args=(r,)) for r in range(NR)]
    for t in ths:
        t.start()
    alive = join_all(ths, 900)
    cap_s = time.perf_counter() - t0
    c1 = time.time_ns()
    if any(errs) or any(alive):
        for e in errs:
            if e:
                print(e)
        res.update(ok=False, cap_errors=[e[:2000] for e in errs if e],
                   cap_hung=alive, cap_tokens=cap_tokens)
        save(res, args.json)
        sys.exit(2)

    n = len(cap_tokens)
    ms_tok = cap_s * 1000 / max(n, 1)
    res.update(cap_tokens=cap_tokens, cap_margins=cap_margins,
                cap_ms_tok=ms_tok, cap_wall_s=cap_s, cap_step_ms=cap_step_ms,
                cap_tid=tids_c, cap_t0_ns=c0, cap_t1_ns=c1,
                votes_match_across_ranks=all(
                    votes[r][:n - 1] == votes[0][:n - 1] for r in range(NR)))
    log("TP4-captured tokens:", cap_tokens)
    log("ms/tok captured: %.1f (eager %.1f)"
        % (ms_tok, res.get("eager_ms_tok", 0.0)))
    log("step ms p50 per rank:", [_p50(v) for v in cap_step_ms])

    if TIMING:
        nst = [len(v) for v in cap_step_ms]
        res["timing_ms_per_step"] = [
            {k: round(v / max(nst[r], 1), 4) for k, v in stats[r].items()}
            for r in range(NR)]
        res["timing_steps"] = nst
        res["timing_phase_cum"] = phase_cum
    res["pin"] = {"enabled": PIN != "0", "mode": PIN, "cpulist_eager": pins_e,
                  "cpulist_cap": pins_c}
    res["cap_thread_cpu"] = cpu_c

    # ---- gates (canonical semantics) ----
    if args.skip_eager:
        res["first_divergence_vs_eager"] = None
        res["bitwise_vs_eager"] = None
    else:
        m = min(len(cap_tokens), len(eager_tokens))
        div_eager = next((i for i in range(m)
                          if cap_tokens[i] != eager_tokens[i]), None)
        res["first_divergence_vs_eager"] = div_eager
        res["bitwise_vs_eager"] = (div_eager is None and
                                   len(cap_tokens) == len(eager_tokens))
    if "ref_tokens" in res:
        m2 = min(len(cap_tokens), len(res["ref_tokens"]))
        div_hf = next((i for i in range(m2)
                       if cap_tokens[i] != res["ref_tokens"][i]), None)
        res["first_divergence_vs_hf"] = div_hf
    if args.skip_eager:
        res["ok"] = bool(res["votes_match_across_ranks"]) and (
            len(cap_tokens) == args.max_new)
    else:
        res["ok"] = res["bitwise_vs_eager"] or (
            res["first_divergence_vs_eager"] is not None
            and len(cap_margins) > res["first_divergence_vs_eager"]
            and cap_margins[res["first_divergence_vs_eager"]] < 0.25)
    log("captured-vs-eager first divergence:",
        res["first_divergence_vs_eager"],
        "| vs HF:", res.get("first_divergence_vs_hf"),
        "| min margin:", min(cap_margins) if cap_margins else None)

    # ---- M9TP4_DEVTIME=1: uncontended per-rank micro-benchmark -----------
    # (diagnostic only; runs AFTER the measured decode, main thread, one
    # device at a time, CUDA events over 10 reps: stream time of one step's
    # graph replays, and of the eager closures + exact-S attention.)
    if os.environ.get("M9TP4_DEVTIME", "0") == "1":
        devt = []
        for r in range(NR):
            m = models[r]
            dev = DEV_BASE + r
            row = {"rank": r}
            with torch.cuda.device(dev):
                torch.cuda.synchronize(dev)
                gA = [getattr(g, "g", g) for g in m.gA]
                gB = [getattr(g, "g", g) for g in m.gB]
                gC = getattr(m.gC, "g", m.gC)
                s_at = min(m.kv[0][0].shape[0] - 2, 40)

                def bench(fn, reps=10):
                    fn()
                    torch.cuda.synchronize(dev)
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(reps):
                        fn()
                    e1.record()
                    torch.cuda.synchronize(dev)
                    return round(e0.elapsed_time(e1) / reps, 3)

                def graphs():
                    for li in range(m.L):
                        if gA[li] is not None:
                            gA[li].replay()
                        if gB[li] is not None:
                            gB[li].replay()
                    if gC is not None:
                        gC.replay()

                def eager_closures():
                    for li in range(m.L):
                        if gA[li] is None:
                            m._fn_a(li)
                        if gB[li] is None:
                            m._fn_b(li)
                        m._attn_eager(li, s_at)
                    if gC is None:
                        m._fn_c()

                row["graphs_live"] = [
                    sum(g is not None for g in gA),
                    sum(g is not None for g in gB), int(gC is not None)]
                row["graphs_ms"] = (bench(graphs)
                                    if any(g is not None for g in gA) else 0.0)
                row["eager_closures_ms"] = bench(eager_closures)
                row["kv_len_probe"] = s_at
            devt.append(row)
        res["devtime"] = devt
        log("devtime (uncontended, ms per step):",
            [(x["rank"], x["graphs_ms"], x["eager_closures_ms"]) for x in devt])

    for c in comms:
        ccl.comm_destroy(c)
    save(res, args.json)
    print("TP4 CAPTURED RESULT:",
          "PASS" if res["ok"] else "FAIL (div_vs_eager=%s)"
          % res["first_divergence_vs_eager"])
    sys.exit(0 if res["ok"] else 1)


def save(res, path):
    os.makedirs(OUT, exist_ok=True)
    p = path or os.path.join(OUT, "tp4_captured_campaign.json")
    json.dump(res, open(p, "w"), indent=1, default=str)
    log("saved", p)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(3)
