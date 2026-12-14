#!/usr/bin/env python
"""M11.1 work item 4 (THE GATE) -- CP-TP4 SERVED column.

OpenAI-compatible eval server (same HTTP shell as arm CP, eval_8b_server_paged.py:
/v1/chat/completions, /v1/completions, GET /health) whose engine is the cp-tp4
campaign's CAPTURED TP4 decoder -- vendored_vllm/m9_tp4_captured.py::CapturedTP4,
UNMODIFIED -- thread per rank on cards 4-7, eager ctypes infiniccl collectives
between the per-rank graph replays (the m9tp4_runner.py measured system).

Why this shape (MILESTONE-M11.1): the tp1 CP server builds through
m8_vllm_paged.build_all on a single device (no DistConfig anywhere in that
stack), so "TP4-shard the captured paged server" is realised by serving from
the campaign's TP4 captured decoder -- the only TP4 captured path that exists.

Parameterised WITHOUT touching the frozen module:
  arena / KV rows   CapturedTP4.build_graphs(max_len=CP_TP4_MAXLEN)  (the module
                    always took max_len; only the harness CLI never passed it)
  rope table        TP4Rank(max_tokens=CP_TP4_MAXLEN // 4)
  prefill           eager TP4Rank.forward, CHUNKED when > CP_TP4_PREFILL_CHUNK
                    through the same incremental-cache forward (bounds the
                    transient T x S score matrix at 5k context)

iters 3-4 capture mechanisms are inherited verbatim and required:
  L-spanpool      per-span fresh mempool -> flat allocator cost at high s
  L-lockstepspan  per-span 4-rank barrier -> no capture overlaps a parked hccl
                  collective
  sampled random-input validation with per-(layer, s) eager fallback

Capture-once serving model (as the tp1 CP server, gm83): per-(layer, s)
attention graphs accumulate monotonically across requests. The driver warms
them AHEAD of measured traffic through POST /admin/warm {"positions": N}
(span by span, exactly the span boundaries decode_step would build lazily);
a lazy build inside a served request is counted and flagged.

Gates carried from the campaign (fail closed):
  * captured-vs-TP4-eager token parity, recomputed in-process: short canonical
    probe at startup + a long probe at the warmed context length after every
    /admin/warm (parity failure -> warm reports ok=false)
  * votes match across ranks on EVERY step of EVERY request (per request flag)
  * random-input validation of every captured graph (sampled, in-module)

Per-request accounting (server-internal, same contract as the other legs):
  decode_ms_per_tok = rank-0 decode-loop wall / nsteps (includes the inter-rank
  barrier + argmax sync of the served path); per-step decode_step() walls are
  recorded alongside (p50/mean/max). Cell metric = p50 over the cell's
  requests. Greedy only.
"""
import atexit
import ctypes
import hashlib
import inspect
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = int(sys.argv[1])
WORKTREE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(1, os.path.join(WORKTREE, "tests"))
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))

MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
LAT_OUT = os.environ.get("EVAL_CP_TP4_LATENCY_OUT",
                         os.path.join(WORKTREE, "artifacts/m9/es_cp_tp4_latency.json"))
MAXLEN = int(os.environ.get("CP_TP4_MAXLEN", "8192"))
WARM0 = int(os.environ.get("CP_TP4_WARMUP_POS", "0"))
PCHUNK = int(os.environ.get("CP_TP4_PREFILL_CHUNK", "1024"))
IGNORE_EOS = os.environ.get("CP_TP4_IGNORE_EOS", "1") == "1"
PARITY = os.environ.get("CP_TP4_PARITY", "1") == "1"
JOIN_TIMEOUT_S = float(os.environ.get("CP_TP4_JOIN_TIMEOUT_S", "3600"))
BTO = 900.0            # request-level barrier timeout (s)
PROBE_SHORT = "The capital of France is"
PROBE_FILLER = "The quick brown fox jumps over the lazy dog. "
EOS = (151645, 151643)

import torch  # noqa: E402  (order mirrors m9tp4_runner: torch, m9ccl, model)

NR = 4
DEV_BASE = 4
GAT_SPAN = 65
models = [None] * NR
comms = [None] * NR
TOK = None
CCL = None
PROV = {}
WARMS = []
REQS = []        # per-request records, current cell
ALL_REQS = []    # cumulative
CUR = {"cell": "startup"}
PARITY_LOG = []  # every parity probe run (startup + after each warm)
lock = threading.Lock()


def log(*a):
    print("[eval8b-CPTP4]", *a, flush=True)


def _md5(path):
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except OSError:
        return None


def _p50(v):
    s = sorted(v)
    return s[len(s) // 2] if s else None


def gpu_mem_mib():
    """used MiB per GPU index from ht-smi (cards this server owns = 4..7)."""
    try:
        out = subprocess.run(["ht-smi"], capture_output=True, text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001
        return None
    res = {}
    blocks = out.split("+---")
    for b in blocks:
        m = re.search(r"\|\s*(\d+)\s+Mars X203", b)
        if not m:
            continue
        mem = re.search(r"(\d+)/(\d+) MiB", b)
        if mem:
            res[int(m.group(1))] = {"used_mib": int(mem.group(1)), "total_mib": int(mem.group(2))}
    return res


# ---------------------------------------------------------------- engine ----
def _prefill(m, ids):
    """Eager TP4 prefill. <= CP_TP4_PREFILL_CHUNK tokens (or chunk=0) is exactly
    CapturedTP4.prefill (the harness path). Longer prompts go through the SAME
    TP4Rank.forward in chunks (incremental cache append, causal mask with
    base=caches['len'])."""
    if PCHUNK <= 0 or len(ids) <= PCHUNK:
        return m.prefill(ids)
    caches = m.new_cache()
    logits = None
    for i in range(0, len(ids), PCHUNK):
        logits = m.forward(ids[i:i + PCHUNK], caches)
    return logits, caches


def _run_ranks(fn, barrier=None):
    errs = [None] * NR
    ths = [None] * NR

    def wrap(r):
        try:
            fn(r)
        except Exception:  # noqa: BLE001
            errs[r] = traceback.format_exc()
            # Fail the co-ranks NOW rather than after a timeout. Two barriers can
            # hold them: this request's barrier, and the frozen module's
            # class-level span barrier (threading.Barrier, no timeout) if the
            # rank died inside _build_attn_graphs. Both are per-process and we
            # fail closed after any rank failure, so breaking them is safe.
            if barrier is not None:
                barrier.abort()
            try:
                sb = getattr(type(models[r]), "_SPAN_BARRIER", None)
                if sb is not None:
                    sb.abort()
            except Exception:  # noqa: BLE001
                pass

    t_all = time.perf_counter()
    for r in range(NR):
        ths[r] = threading.Thread(target=wrap, args=(r,), daemon=True)
        ths[r].start()
    for t in ths:
        t.join(max(5.0, JOIN_TIMEOUT_S - (time.perf_counter() - t_all)))
    alive = [t.is_alive() for t in ths]
    if any(errs) or any(alive):
        raise RuntimeError("rank threads failed: alive=%s errs=%s"
                           % (alive, [(e or "")[-700:] for e in errs if e]))


def _stream_captured(ids, max_new, ignore_eos):
    """Captured decode -- the m9tp4_runner cap_rank loop verbatim (prefill ->
    seed_cache -> per-step decode_step, token published by rank 0 before a
    4-rank barrier). ignore_eos only removes the EOS break."""
    barrier = threading.Barrier(NR)
    st = {"token": None, "stop": False}
    votes = [[] for _ in range(NR)]
    step_ms = [[] for _ in range(NR)]

    def fn(r):
        m = models[r]
        torch.cuda.set_device(m.torch_dev)
        tp0 = time.perf_counter()
        logits, caches = _prefill(m, ids)
        s = m.seed_cache(caches)
        vote = int(logits[-1].float().argmax())
        if r == 0:
            st["t_dec0"] = time.perf_counter()
            st["prefill_s"] = st["t_dec0"] - tp0
            st["tokens"] = [vote]
            st["eos_seen"] = vote in EOS
            st["eos_suppressed"] = 0
            st["token"] = vote
        barrier.wait(BTO)
        for _ in range(max_new - 1):
            ts = time.perf_counter()
            lg = m.decode_step(st["token"], s)
            step_ms[r].append((time.perf_counter() - ts) * 1000.0)
            vote = int(lg[0].float().argmax())
            votes[r].append(vote)
            if r == 0:
                st["token"] = vote
                st["tokens"].append(vote)
                if vote in EOS:
                    st["eos_seen"] = True
                    if ignore_eos:
                        st["eos_suppressed"] += 1
                    else:
                        st["stop"] = True
            barrier.wait(BTO)
            s += 1
            if st["stop"]:
                break
        if r == 0:
            st["t_dec1"] = time.perf_counter()

    _run_ranks(fn, barrier)
    toks = st["tokens"]
    nsteps = len(toks) - 1
    out = {"tokens": toks, "gen_tokens": len(toks), "nsteps": nsteps,
           "prefill_s": round(st["prefill_s"], 4),
           "eos_seen": st["eos_seen"], "eos_suppressed": st["eos_suppressed"],
           "stopped_early": st["stop"],
           "votes_match": bool(len(votes[0]) == nsteps
                               and all(votes[r] == votes[0] for r in range(NR))),
           "step_ms_p50": _p50(step_ms[0]),
           "step_ms_mean": (sum(step_ms[0]) / len(step_ms[0])) if step_ms[0] else None,
           "step_ms_max": max(step_ms[0]) if step_ms[0] else None}
    if nsteps > 0:
        out["decode_s"] = round(st["t_dec1"] - st["t_dec0"], 4)
    return out


def _stream_eager(ids, max_new, ignore_eos):
    """TP4-eager reference -- the m9tp4_runner eager_rank loop verbatim (only
    the EOS break is made optional). Parity baseline for the captured path."""
    barrier = threading.Barrier(NR)
    st = {"token": None, "stop": False}
    step_ms = [[] for _ in range(NR)]

    def fn(r):
        m = models[r]
        torch.cuda.set_device(m.torch_dev)
        logits, caches = _prefill(m, ids)
        vote = int(logits[-1].float().argmax())
        if r == 0:
            st["tokens"] = [vote]
            st["token"] = vote
        barrier.wait(BTO)
        for _ in range(max_new - 1):
            t = st["token"]
            if t in EOS and not ignore_eos:
                break
            ts = time.perf_counter()
            logits = m.forward([t], caches)
            step_ms[r].append((time.perf_counter() - ts) * 1000.0)
            vote = int(logits[-1].float().argmax())
            if r == 0:
                st["token"] = vote
                st["tokens"].append(vote)
            barrier.wait(BTO)

    _run_ranks(fn, barrier)
    return {"tokens": st["tokens"], "eager_step_ms_p50": _p50(step_ms[0])}


def parity_probe(label, ids, max_new, ignore_eos):
    t0 = time.perf_counter()
    e = _stream_eager(ids, max_new, ignore_eos)
    c = _stream_captured(ids, max_new, ignore_eos)
    return {"label": label, "prompt_tokens": len(ids), "max_new": max_new,
            "steps_compared": c["nsteps"],
            "kv_len_first_step": len(ids),
            "eager_tokens": e["tokens"], "captured_tokens": c["tokens"],
            "bitwise_vs_eager_tokens": bool(e["tokens"] == c["tokens"]),
            "votes_match": c["votes_match"],
            "eager_step_ms_p50": e["eager_step_ms_p50"],
            "captured_step_ms_p50": c["step_ms_p50"],
            "wall_s": round(time.perf_counter() - t0, 1)}


def warm_to(target):
    """Build per-(layer, s) attention graphs for every s < target, span by span
    with the module's own _build_attn_graphs (per-span pools + 4-rank lockstep
    barriers inside). Span boundaries are exactly those decode_step would build
    lazily: hi = min(s + GAT_SPAN, max_len - 1), s = first unbuilt position.
    All ranks iterate ONE precomputed list so the class-level span barrier can
    never be left with a missing party."""
    target = int(min(int(target), MAXLEN))
    his = []
    hi = models[0]._gat_hi
    while hi < target - 1:
        hi = min(hi + 1 + GAT_SPAN, MAXLEN - 1)
        his.append(hi)
    res = [None] * NR

    def fn(r):
        m = models[r]
        t0 = time.perf_counter()
        g0 = len(m.gat)
        mem0 = torch.cuda.memory_reserved(m.torch_dev)
        spans = []
        for h in his:
            ts = time.perf_counter()
            m._build_attn_graphs(h)
            spans.append({"hi": h, "s": round(time.perf_counter() - ts, 2),
                          "reserved_gb": round(torch.cuda.memory_reserved(m.torch_dev) / 2 ** 30, 2)})
        res[r] = {"spans": len(spans), "wall_s": round(time.perf_counter() - t0, 1),
                  "graphs_before": g0, "graphs_after": len(m.gat),
                  "gat_hi": m._gat_hi,
                  "reserved_gb_before": round(mem0 / 2 ** 30, 2),
                  "reserved_gb_after": round(torch.cuda.memory_reserved(m.torch_dev) / 2 ** 30, 2),
                  "span_wall_s": [x["s"] for x in spans],
                  "span_reserved_gb": [x["reserved_gb"] for x in spans]}

    _run_ranks(fn)
    expect = (models[0]._gat_hi + 1) * models[0].L
    w = {"target": target, "gat_hi": models[0]._gat_hi, "positions_covered": models[0]._gat_hi + 1,
         "per_rank": res,
         "attn_graphs_per_rank": [len(m.gat) for m in models],
         "attn_eager_fallbacks_per_rank": [expect - len(m.gat) for m in models],
         "gpu_mem_mib": gpu_mem_mib(), "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    mem = w["gpu_mem_mib"]
    mem_used = ([mem.get(i, {}).get("used_mib") for i in range(DEV_BASE, DEV_BASE + NR)]
                if mem else None)
    log("warm -> positions<%d: %d spans, %.1fs, attn graphs/rank %s, fallbacks %s, used MiB %s"
        % (target, len(his), max(x["wall_s"] for x in res), w["attn_graphs_per_rank"],
           w["attn_eager_fallbacks_per_rank"], mem_used))
    return w


def run_probes(target):
    """Short canonical probe + long probe at the warmed context length."""
    probes = [parity_probe("short_canonical", TOK(PROBE_SHORT)["input_ids"], 32, False)]
    long_pos = min(target - 40, MAXLEN - 64)
    if long_pos >= 192:
        ids = TOK(PROBE_FILLER * (long_pos // 6 + 4))["input_ids"][:long_pos]
        probes.append(parity_probe("long_at_%d" % len(ids), ids, 32, True))
    return probes


def server_info():
    return {"arm": "CP-TP4-captured-served", "tp": NR, "devices": list(range(DEV_BASE, DEV_BASE + NR)),
            "maxlen": MAXLEN, "prefill_chunk": PCHUNK, "ignore_eos": IGNORE_EOS,
            "cell": CUR["cell"],
            "gat_hi": models[0]._gat_hi if models[0] is not None else None,
            "attn_graphs_per_rank": [len(m.gat) for m in models if m is not None],
            "base_graphs_per_rank": [[sum(g is not None for g in m.gA), sum(g is not None for g in m.gB),
                                      int(m.gC is not None)] for m in models if m is not None],
            "reserved_gb_per_rank": [round(torch.cuda.memory_reserved(m.torch_dev) / 2 ** 30, 2)
                                     for m in models if m is not None]}


# ---------------------------------------------------------------- metrics ----
def _view(reqs):
    if not reqs:
        return {"request_count": 0, "total_gen_tokens": 0}
    d = sorted(r["decode_ms_per_tok"] for r in reqs if r.get("decode_ms_per_tok") is not None)
    sp = [r["step_ms_p50"] for r in reqs if r.get("step_ms_p50") is not None]
    pre = [r["prefill_ms_per_tok"] for r in reqs if r.get("prefill_ms_per_tok") is not None]
    e2e = [r["e2e_s"] for r in reqs if r.get("e2e_s") is not None]
    return {
        "request_count": len(reqs),
        "total_gen_tokens": sum(r.get("gen_tokens", 0) for r in reqs),
        "decode_ms_per_tok_p50": d[len(d) // 2] if d else None,
        "decode_ms_per_tok_p90": d[int(len(d) * 0.9)] if d else None,
        "decode_ms_per_tok_mean": (sum(d) / len(d)) if d else None,
        "decode_step_p50_mean": (sum(sp) / len(sp)) if sp else None,
        "prefill_ms_per_tok_mean": (sum(pre) / len(pre)) if pre else None,
        "prefill_prompt_tokens_total": sum(r.get("prompt_tokens", 0) for r in reqs),
        "e2e_seconds_mean": (sum(e2e) / len(e2e)) if e2e else None,
        "errors": sum(1 for r in reqs if r.get("error")),
        "eos_suppressed": sum(r.get("eos_suppressed", 0) for r in reqs),
        "lazy_build_requests": sum(1 for r in reqs if r.get("lazy_positions", 0) > 0),
        "lazy_positions": sum(r.get("lazy_positions", 0) for r in reqs),
        "votes_mismatch_requests": sum(1 for r in reqs if not r.get("votes_match", True)),
        "requests_detail": reqs,
    }


def stats_doc():
    return {"arm": "CP-TP4-captured-served", "cell": CUR["cell"], "model": MODEL_DIR,
            **_view(REQS), "cumulative": {k: v for k, v in _view(ALL_REQS).items()
                                          if k != "requests_detail"},
            "server": server_info(), "parity": PARITY_LOG, "warms": WARMS,
            "provenance": PROV, "gpu_mem_mib": gpu_mem_mib(),
            "dumped_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def dump_metrics():
    try:
        os.makedirs(os.path.dirname(LAT_OUT), exist_ok=True)
        json.dump(stats_doc(), open(LAT_OUT, "w"), indent=1)
        log("stats JSON -> %s (cell=%s reqs=%d)" % (LAT_OUT, CUR["cell"], len(REQS)))
    except Exception as e:  # noqa: BLE001
        log("stats dump FAILED: %s" % e)


def on_term(*_a):
    try:
        dump_metrics()
    finally:
        os._exit(0)          # skip vendor teardown (Stage-1 hang signature)


signal.signal(signal.SIGTERM, on_term)
atexit.register(dump_metrics)


# ----------------------------------------------------------------- build ----
def build():
    global TOK, CCL
    import m9ccl
    from m9_tp4_model import TP4Rank, LIBIRT
    from m9_tp4_captured import CapturedTP4
    from transformers import AutoTokenizer

    files = {"vendored_vllm/m9_tp4_captured.py": os.path.join(WORKTREE, "vendored_vllm", "m9_tp4_captured.py"),
             "vendored_vllm/m9_tp4_model.py": os.path.join(WORKTREE, "vendored_vllm", "m9_tp4_model.py"),
             "tests/m9ccl.py": os.path.join(WORKTREE, "tests", "m9ccl.py"),
             "tests/m11_cp_tp4_server.py": os.path.abspath(__file__)}
    PROV.update({"md5": {k: _md5(v) for k, v in files.items()},
                 "captured_module_file": inspect.getfile(CapturedTP4),
                 "model_module_file": inspect.getfile(TP4Rank),
                 "ccl_module_file": inspect.getfile(m9ccl),
                 "torch": torch.__version__, "maxlen": MAXLEN,
                 "prefill_chunk": PCHUNK, "ignore_eos": IGNORE_EOS})
    if "/vendored_vllm/" not in PROV["captured_module_file"]:
        raise SystemExit("wrong module resolution: %s" % PROV["captured_module_file"])
    log("measured module:", PROV["captured_module_file"], "md5",
        PROV["md5"]["vendored_vllm/m9_tp4_captured.py"])
    TOK = AutoTokenizer.from_pretrained(MODEL_DIR)

    # ---- comms + per-rank load + serialized build_graphs: identical to m9tp4_runner
    CCL = m9ccl.CCL()
    rt_set = ctypes.CDLL(LIBIRT)._ZN6infini2rt7runtime9SetDeviceEi
    rt_set.argtypes = [ctypes.c_int]
    rt_set(DEV_BASE)
    uid = CCL.get_unique_id()
    errs = [None] * NR

    def init_rank(r):
        try:
            assert rt_set(DEV_BASE + r) == 0
            torch.cuda.set_device(DEV_BASE + r)
            comms[r], rc = CCL.comm_init_rank(NR, uid, r)
            if rc:
                errs[r] = m9ccl.str_result(rc)
        except Exception:  # noqa: BLE001
            errs[r] = traceback.format_exc()

    _run_ranks(init_rank)
    if any(errs):
        raise SystemExit("comm init FAILED: %s" % errs)

    t0 = time.perf_counter()

    def load_rank(r):
        # rope table: MAXLEN // 4 * 4 = MAXLEN positions
        models[r] = CapturedTP4(r, MODEL_DIR, CCL, comms[r], max_tokens=max(1, MAXLEN // 4))
        torch.cuda.synchronize(DEV_BASE + r)

    _run_ranks(load_rank)
    load_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    for r in range(NR):          # F-M9-13: capture state is process-wide
        models[r].build_graphs(MAXLEN)
    PROV["load_s"] = round(load_s, 1)
    PROV["base_capture_s"] = round(time.perf_counter() - t1, 1)
    PROV["mem_gb_weights_per_rank"] = [round(m.mem_gb, 2) for m in models]
    log("loaded 4 ranks in %.1fs, base graphs in %.1fs; base graphs live %s"
        % (load_s, PROV["base_capture_s"], server_info()["base_graphs_per_rank"]))

    if WARM0 > 0:
        WARMS.append(warm_to(WARM0))
    if PARITY:
        t2 = time.perf_counter()
        PARITY_LOG.extend(run_probes(models[0]._gat_hi + 1))
        PROV["startup_probe_s"] = round(time.perf_counter() - t2, 1)
        for p in PARITY_LOG:
            log("parity %s: bitwise_vs_eager_tokens=%s votes_match=%s steps=%d"
                % (p["label"], p["bitwise_vs_eager_tokens"], p["votes_match"], p["steps_compared"]))
        if not all(p["bitwise_vs_eager_tokens"] and p["votes_match"] for p in PARITY_LOG):
            log("PARITY_FAIL at startup -> refusing to serve")
            dump_metrics()
            os._exit(3)


# ---------------------------------------------------------------- handler ----
def _generate(prompt, max_new, ignore_eos):
    t_req = time.perf_counter()
    ids = TOK(prompt)["input_ids"]
    P = len(ids)
    hi0 = models[0]._gat_hi
    rec = {"prompt_tokens": P, "max_new": max_new, "at": time.strftime("%H:%M:%S")}
    if P + max_new > MAXLEN:
        rec["error"] = "prompt(%d)+max_new(%d) exceeds CP_TP4_MAXLEN=%d arena" % (P, max_new, MAXLEN)
        rec["e2e_s"] = round(time.perf_counter() - t_req, 3)
        REQS.append(rec)
        ALL_REQS.append(dict(rec))
        dump_metrics()
        raise ValueError(rec["error"])
    try:
        out = _stream_captured(ids, max_new, ignore_eos)
    except Exception as e:  # noqa: BLE001
        rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:400])
        rec["e2e_s"] = round(time.perf_counter() - t_req, 3)
        REQS.append(rec)
        ALL_REQS.append(dict(rec))
        dump_metrics()
        log("REQUEST FAILED -> failing closed:", rec["error"])
        threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
        raise
    n = out["nsteps"]
    rec.update({"gen_tokens": out["gen_tokens"], "nsteps": n,
                "votes_match": out["votes_match"],
                "decode_ms_per_tok": (round(out["decode_s"] * 1000.0 / n, 4) if n else None),
                "step_ms_p50": out["step_ms_p50"], "step_ms_mean": out["step_ms_mean"],
                "step_ms_max": out["step_ms_max"],
                "prefill_ms_per_tok": (round(out["prefill_s"] * 1000.0 / P, 4) if P else None),
                "prefill_s": out["prefill_s"], "e2e_s": None,
                "eos_seen": out["eos_seen"], "eos_suppressed": out["eos_suppressed"],
                "stopped_early": out["stopped_early"],
                "lazy_positions": models[0]._gat_hi - hi0})
    rec["e2e_s"] = round(time.perf_counter() - t_req, 3)
    REQS.append(rec)
    ALL_REQS.append(dict(rec))
    dump_metrics()
    log("gen %d tok (P=%d) in %.1fs | decode %.2f ms/tok (loop) step p50 %.2f | prefill %.1fs | votes %s"
        % (out["gen_tokens"], P, rec["e2e_s"], rec["decode_ms_per_tok"] or 0.0,
           out["step_ms_p50"] or 0.0, out["prefill_s"], out["votes_match"]))
    return out["tokens"], P


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok", "arm": "CP-TP4", **server_info()})
        elif self.path == "/admin/stats":
            self._json(200, stats_doc())
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            req = json.loads(raw) if raw else {}
        except ValueError:
            self._json(400, {"error": "bad json"})
            return
        if self.path == "/admin/warm":
            with lock:
                t0 = time.perf_counter()
                w = warm_to(int(req.get("positions", 0)))
                probes = run_probes(w["target"]) if PARITY else []
                PARITY_LOG.extend(probes)
                # campaign gate semantics: parity + votes are the gates; eager
                # fallbacks are DIAGNOSTICS (recorded, reported in every row).
                ok = all(p["bitwise_vs_eager_tokens"] and p["votes_match"] for p in probes)
                w.update({"probes": probes, "ok": bool(ok),
                          "wall_s_incl_probes": round(time.perf_counter() - t0, 1)})
                WARMS.append(w)
                for p in probes:
                    log("parity %s: bitwise_vs_eager_tokens=%s votes_match=%s steps=%d"
                        % (p["label"], p["bitwise_vs_eager_tokens"], p["votes_match"], p["steps_compared"]))
                dump_metrics()
            self._json(200, w)
        elif self.path == "/admin/begin":
            with lock:
                CUR["cell"] = str(req.get("cell", "cell"))
                REQS.clear()
            log("=== cell %s ===" % CUR["cell"])
            self._json(200, {"ok": True, "cell": CUR["cell"]})
        elif self.path.endswith("/chat/completions") or self.path.endswith("/completions"):
            if self.path.endswith("/chat/completions"):
                prompt = "".join(m.get("content", "") for m in req.get("messages", [])
                                 if m.get("role") == "user")
            else:
                p = req.get("prompt", "")
                prompt = p if isinstance(p, str) else "".join(x if isinstance(x, str) else x.get("text", "")
                                                              for x in p)
            max_new = int(req.get("max_tokens", 512) or 512)
            ig = bool(req.get("ignore_eos", IGNORE_EOS))
            rid = "chatcmpl-%d" % time.time_ns()
            try:
                with lock:
                    toks, n_prompt = _generate(prompt, max_new, ig)
            except Exception as e:  # noqa: BLE001
                self._json(500 if not isinstance(e, ValueError) else 400, {"error": str(e)[:500]})
                return
            text = TOK.decode(toks)
            self._json(200, {"id": rid, "object": "chat.completion", "created": int(time.time()),
                             "model": req.get("model", "qwen3-8b-legCP-tp4"),
                             "choices": [{"index": 0,
                                          "message": {"role": "assistant", "content": text},
                                          "text": text, "finish_reason": "length"}],
                             # evalscope parses this with its own pydantic ModelUsage:
                             # usage.total_tokens is REQUIRED (int) -- attempt 1 of
                             # the column was rejected for omitting it.
                             "usage": {"prompt_tokens": n_prompt,
                                       "completion_tokens": len(toks),
                                       "total_tokens": n_prompt + len(toks)}})
        else:
            self._json(404, {"error": "not found"})


if __name__ == "__main__":
    t0 = time.perf_counter()
    build()
    log("ready in %.0fs, port %d" % (time.perf_counter() - t0, PORT))
    srv = HTTPServer(("127.0.0.1", PORT), Handler)   # single-threaded: one request at a time
    srv.serve_forever()
