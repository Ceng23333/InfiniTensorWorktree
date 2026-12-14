"""OpenAI-compatible eval server — arm CP-B: CAPTURED PAGED decoder, BATCHED (M9 P-parallel).

Usage: eval_8b_server_paged_batched.py <port> [worktree]

Request-parallel variant of tests/eval_8b_server_paged.py (arm CP). Real P>1:
up to $EVAL_PAGED_CONC (default 4) requests are ACTIVE simultaneously in the
paged service; each decode step round-robins dec.step(req, tok) across ALL
active requests in ONE loop — the gm83-proven interleave pattern
(vendored_vllm/m9_captured_paged.py stage gm83). NOTE: interleave is
request-level concurrency (one captured B=1 decode graph replayed per active
request per step), NOT kernel-level batch fusion.

Architecture (ic context is thread-local -> ALL device work in the MAIN
thread — the 20261209 smoke test proved device calls from a spawned worker
thread land in a foreign context and corrupt generation):
  MAIN thread: build, then THE single decode loop (admit up to CONC jobs,
  interleave dec.step round-robin, release finished, admit new).
  ThreadingHTTPServer handler threads: parse + tokenize only, enqueue job,
  wait on per-job events (ev_admitted / ev_done). ALL wall-clock timing is
  measured in the handler thread with one clock — deltas spanning device
  work are only ever taken by the handler thread.

Latency JSON $EVAL_PAGED_BATCHED_LATENCY_OUT (default
artifacts/m9/es_paged_batched_latency.json): per-request records
(admission_wait = queue+prefill; decode_wall under load; ms/tok under load;
step device-ms mean; occupancy), per-step [occupancy, step_ms] log +
occupancy histogram, serving window and tok/s total. Greedy only. Teardown
noise at exit is normal.
"""
import atexit
import contextlib
import json
import os
import queue
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
WORKTREE = sys.argv[2] if len(sys.argv) > 2 else os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(1, os.path.join(WORKTREE, "tests"))  # m9 -> vendored, m8 -> tests

MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
IDX = 0
CONC = int(os.environ.get("EVAL_PAGED_CONC", "4"))
LAT_OUT = os.environ.get("EVAL_PAGED_BATCHED_LATENCY_OUT",
                         os.path.join(WORKTREE, "artifacts/m9/es_paged_batched_latency.json"))

import torch as _t
import m8_vllm_paged as m8
import m9_captured_paged as m9cap   # vendored copy: CapturedPagedDecoder

MP = MS = SVC = TOK = CFG = None
DEC = None
DEVNULL = open(os.devnull, "w")

EOS_IDS = {151645, 151643}

METRICS = {
    "arm": "CPB-captured-paged-batched", "model": MODEL_DIR,
    "conc": CONC,
    "requests": 0, "total_gen_tokens": 0, "errors": 0,
    "decode_ms_per_tok": [],        # per request: decode wall under load / steps
    "admission_wait_s": [],         # arrival -> admitted (queue + prefill)
    "e2e_seconds": [],              # arrival -> done (incl. queue)
    "per_request": [],
    "decode_step_log": [],          # [occupancy, step_ms] per decode step
    "occupancy_hist": {},           # occupancy -> n steps
}

_LOCK = threading.Lock()   # guards METRICS appends
_Q = queue.Queue()
_SENTINEL = object()


class _Req:
    __slots__ = ("req", "ids", "max_new", "cur", "text_toks", "nsteps",
                 "admitted_ev", "done_ev", "dec_ms", "occ_admit",
                 "occ_seen", "error", "ptoks")

    def __init__(self, ids, max_new):
        self.req = f"req-{time.time_ns()}"
        self.ids = ids
        self.max_new = max_new
        self.ptoks = len(ids)
        self.cur = None
        self.text_toks = []
        self.nsteps = 0
        self.admitted_ev = threading.Event()
        self.done_ev = threading.Event()
        self.dec_ms = 0.0        # sum of this request's dec.step spans (ms, decode-loop clock)
        self.occ_admit = 0
        self.occ_seen = []
        self.error = None


def dump_metrics(*_a):
    d = METRICS["decode_ms_per_tok"]
    dec_sorted = sorted(d)
    p50 = dec_sorted[len(dec_sorted) // 2] if d else None
    p90 = dec_sorted[int(len(d) * 0.9)] if d else None
    aw = METRICS["admission_wait_s"]
    pr = METRICS["per_request"]
    if pr:
        win = max(r["done_at"] for r in pr) - min(r["arrival_at"] for r in pr)
    else:
        win = None
    out = {
        "arm": METRICS["arm"], "model": METRICS["model"], "conc": METRICS["conc"],
        "request_count": METRICS["requests"],
        "total_gen_tokens": METRICS["total_gen_tokens"],
        "decode_ms_per_tok_p50": p50, "decode_ms_per_tok_p90": p90,
        "decode_ms_per_tok_mean": (sum(d) / len(d)) if d else None,
        "admission_wait_s_mean": (sum(aw) / len(aw)) if aw else None,
        "e2e_seconds": METRICS["e2e_seconds"],
        "e2e_seconds_p50": (sorted(METRICS["e2e_seconds"])[len(METRICS["e2e_seconds"]) // 2]
                            if METRICS["e2e_seconds"] else None),
        "serving_window_s": round(win, 3) if win else None,
        "tok_s_total_server_window": round(METRICS["total_gen_tokens"] / win, 2)
                                     if win and win > 0 else None,
        "occupancy_hist": METRICS["occupancy_hist"],
        "mean_occupancy": ((sum(k * v for k, v in METRICS["occupancy_hist"].items())
                            / sum(METRICS["occupancy_hist"].values()))
                           if METRICS["occupancy_hist"] else None),
        "errors": METRICS["errors"],
        "per_request": pr,
        "decode_step_log": METRICS["decode_step_log"],
        "timing_note": "ALL wall metrics are handler-thread clock (single clock "
                       "per request; deltas never span threads). admission_wait_s "
                       "= arrival->admitted (queue wait + eager prefill). "
                       "decode_ms_per_tok = (admitted->done wall)/decode_steps "
                       "*1000 — ms/tok UNDER LOAD: with gm83 interleave the "
                       "device replays one B=1 graph per active request per "
                       "step, so a request's per-token wall grows ~with "
                       "occupancy while its per-step device time stays flat "
                       "(decode_step_log [occ, step_ms]). tok_s_total_server_"
                       "window = total_gen_tokens / (last done - first arrival).",
        "dumped_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        os.makedirs(os.path.dirname(LAT_OUT), exist_ok=True)
        json.dump(out, open(LAT_OUT, "w"), indent=1)
        print(f"[eval8b-CPB] latency JSON -> {LAT_OUT}: {out['request_count']} reqs, "
              f"{out['total_gen_tokens']} tok, decode p50={p50} p90={p90} ms/tok, "
              f"occ={METRICS['occupancy_hist']}", flush=True)
    except Exception as e:
        print(f"[eval8b-CPB] latency dump FAILED: {e}", flush=True)


signal.signal(signal.SIGTERM, lambda *a: (dump_metrics(), os._exit(0)))
atexit.register(dump_metrics)


def build_arm_cpb():
    global MP, MS, SVC, TOK, CFG, DEC
    t0 = time.perf_counter()
    MP, MS, SVC, TOK, CFG, engine = m8.build_all(MODEL_DIR, pool_source="shim")
    DEC = m9cap.CapturedPagedDecoder(MP, SVC, device_index=IDX)
    DEC.capture()
    _t.cuda.synchronize()
    print(f"[eval8b-CPB] decoder captured once at startup "
          f"(partial={DEC.partial}, segments={len(DEC.capture_names())})", flush=True)
    print(f"[eval8b-CPB] model+capture build {time.perf_counter()-t0:.0f}s "
          f"(conc={CONC})", flush=True)


def _admit(r, occ_admit):
    """Register + eager prefill into the paged service (decode-loop thread).
    Sets admitted_ev when the request is ready to decode."""
    SVC.register(r.req)
    with contextlib.redirect_stdout(DEVNULL):
        nxt = m8.greedy_step(MP, SVC, r.req, _t.tensor(r.ids, dtype=_t.int64), 0)
    _t.cuda.synchronize()
    r.cur = int(nxt.argmax(-1))
    r.occ_admit = occ_admit
    r.admitted_ev.set()
    return r


def _step_one(r, occ):
    """One interleaved captured decode step for request r."""
    t0 = time.time()
    with contextlib.redirect_stdout(DEVNULL):
        lg = DEC.step(r.req, r.cur)
    _t.cuda.synchronize()
    ms = (time.time() - t0) * 1000.0
    r.dec_ms += ms
    r.nsteps += 1
    r.occ_seen.append(occ)
    with _LOCK:
        METRICS["decode_step_log"].append([occ, round(ms, 3)])
        METRICS["occupancy_hist"][occ] = METRICS["occupancy_hist"].get(occ, 0) + 1
    nxt = int(lg.argmax(-1))
    return nxt


def _finish(r):
    """Finalize one finished request (decode-loop thread): release the paged
    slot and mark completion. Counts only — timing lives in the handler."""
    try:
        SVC.release(r.req)
    except Exception:
        pass
    r.done_ev.set()


def _admit_safe(r, occ_admit):
    """Admit with failure isolation: a broken admission returns 500 to that
    request and NEVER kills the single decode loop."""
    try:
        return _admit(r, occ_admit)
    except Exception as e:
        import traceback
        traceback.print_exc()
        r.error = str(e)
        try:
            SVC.release(r.req)
        except Exception:
            pass
        r.done_ev.set()
        return None


def decode_loop():
    """THE single decode loop — runs in the MAIN thread (ic context is
    thread-local and the engine/pool were built in the main thread; device
    calls from any other thread land in a foreign context and corrupt
    generation — proven by the 20261209 smoke test)."""
    while True:
        r = _Q.get()
        if r is _SENTINEL:
            break
        first = _admit_safe(r, 1)
        active = [first] if first is not None else []
        while True:
            # admit pending jobs while slots free (at sweep boundaries)
            while len(active) < CONC:
                try:
                    nxtjob = _Q.get_nowait()
                except queue.Empty:
                    break
                if nxtjob is _SENTINEL:
                    continue
                job = _admit_safe(nxtjob, len(active) + 1)
                if job is not None:
                    active.append(job)
            if not active:
                break
            finished = []
            occ = len(active)
            for r in active:
                try:
                    nxt = _step_one(r, occ)
                    if nxt in EOS_IDS or nxt == TOK.eos_token_id:
                        finished.append(r)          # eos NOT appended (arm CP parity)
                    else:
                        r.text_toks.append(nxt)
                    r.cur = nxt
                    if r.nsteps >= r.max_new:
                        if r not in finished:
                            finished.append(r)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    r.error = str(e)
                    if r not in finished:
                        finished.append(r)
            for r in finished:
                _finish(r)
                active.remove(r)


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
            self._json(200, {"status": "ok", "arm": "CPB", "conc": CONC})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n))
        if self.path.endswith("/chat/completions"):
            prompt = ""
            for m in req.get("messages", []):
                if m.get("role") == "user":
                    prompt = m.get("content", "")
        else:
            prompt = req.get("prompt", "")
        max_new = int(req.get("max_tokens", 512) or 512)
        rid = f"chatcmpl-{time.time_ns()}"
        t0 = time.perf_counter()          # arrival (handler clock)
        ids = TOK(prompt)["input_ids"]
        r = _Req(ids, max_new)
        _Q.put(r)
        r.admitted_ev.wait()
        t_adm = time.perf_counter()       # admitted: queue + prefill done
        r.done_ev.wait()
        t_done = time.perf_counter()      # generation complete
        e2e = t_done - t0
        adm_wait = t_adm - t0
        dec_wall = t_done - t_adm
        if r.error is not None:
            with _LOCK:
                METRICS["errors"] += 1
                METRICS["per_request"].append({
                    "req": r.req, "error": r.error,
                    "arrival_at": round(t0, 3), "done_at": round(t_done, 3)})
            self._json(500, {"error": r.error})
            return
        ntok = len(r.text_toks)
        ms_tok = (dec_wall / r.nsteps * 1000.0) if r.nsteps else 0.0
        step_dev_ms = (r.dec_ms / r.nsteps) if r.nsteps else 0.0
        with _LOCK:
            METRICS["requests"] += 1
            METRICS["total_gen_tokens"] += ntok
            METRICS["decode_ms_per_tok"].append(round(ms_tok, 4))
            METRICS["admission_wait_s"].append(round(adm_wait, 4))
            METRICS["e2e_seconds"].append(round(e2e, 3))
            METRICS["per_request"].append({
                "req": r.req, "prompt_tokens": r.ptoks, "gen_tokens": ntok,
                "admission_wait_s": round(adm_wait, 4),
                "decode_wall_s": round(dec_wall, 3),
                "decode_ms_per_tok": round(ms_tok, 4),
                "step_device_ms_mean": round(step_dev_ms, 3),
                "decode_steps": r.nsteps,
                "occ_at_admission": r.occ_admit,
                "occ_mean": (round(sum(r.occ_seen) / len(r.occ_seen), 2)
                             if r.occ_seen else None),
                "e2e_s": round(e2e, 3),
                "arrival_at": round(t0, 3), "done_at": round(t_done, 3),
            })
        print(f"[eval8b-CPB] gen {ntok} tok e2e {e2e:.1f}s "
              f"(decode {ms_tok:.2f} ms/tok under load, step device {step_dev_ms:.2f} ms, "
              f"admission {adm_wait:.2f}s, occ@admit {r.occ_admit})", flush=True)
        text = TOK.decode(r.text_toks)
        resp = {
            "id": rid, "object": "chat.completion", "created": int(time.time()),
            "model": req.get("model", "qwen3-8b-legCP-paged-batched"),
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": text},
                         "text": text, "finish_reason": "length"}],
            "usage": {"prompt_tokens": r.ptoks,
                      "completion_tokens": ntok, "total_tokens": ntok},
        }
        self._json(200, resp)


class _Srv(ThreadingHTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    t0 = time.perf_counter()
    build_arm_cpb()          # ALL device work in the main thread (ic thread-local)
    srv = _Srv(("127.0.0.1", PORT), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True, name="http")
    th.start()
    print(f"[eval8b-CPB] ready in {time.perf_counter()-t0:.0f}s, port {PORT}, "
          f"conc {CONC}", flush=True)
    decode_loop()            # main thread IS the single decode loop
