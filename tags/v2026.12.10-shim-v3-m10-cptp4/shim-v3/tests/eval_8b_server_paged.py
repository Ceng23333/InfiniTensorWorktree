"""OpenAI-compatible eval server — arm CP: CAPTURED PAGED decoder (M9, W3).

Usage: eval_8b_server_paged.py <port> [worktree]

Mirrors tests/eval_8b_server.py arm C's HTTP surface (/v1/chat/completions,
/v1/completions, greedy n=1) plus GET /health. Model built ONCE at startup:
  m8_vllm_paged.build_all(model_dir, pool_source="shim")  (loads weights)
  CapturedPagedDecoder(mp, svc, device_index=0).capture()   (capture ONCE)
Per request (gate-proven gm83 order, strictly under one lock — ic context is
thread-local, no thread pooling):
  svc.register(req) -> eager prefill m8.greedy_step(mp, svc, req, ids, 0)
  -> decode loop lg = dec.step(req, last_token) -> argmax -> svc.release(req)

Latency metrics are tracked in memory and dumped as JSON on SIGTERM/at exit
to $EVAL_PAGED_LATENCY_OUT (default artifacts/m9/es_paged_latency.json):
request count, total gen tokens, decode ms/tok p50/p90, prefill ms/tok,
e2e per-request seconds.

Fallback (PAGED_FALLBACK_REBUILD=1): per-request decoder rebuild
(prefill -> capture -> steps), like static arm C, if capture-at-startup
corrupts on sequential requests.

Greedy only. Teardown noise at exit is normal (results-before-exit).
"""
import atexit
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = int(sys.argv[1])
WORKTREE = sys.argv[2] if len(sys.argv) > 2 else os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
sys.path.insert(0, os.path.join(WORKTREE, "vendored_vllm"))
sys.path.insert(1, os.path.join(WORKTREE, "tests"))  # m9 -> vendored, m8 -> tests

MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
IDX = 0
MAX_LEN = int(os.environ.get("EVAL_MAX_LEN", "2048"))
LAT_OUT = os.environ.get("EVAL_PAGED_LATENCY_OUT",
                         os.path.join(WORKTREE, "artifacts/m9/es_paged_latency.json"))
REBUILD = os.environ.get("PAGED_FALLBACK_REBUILD", "0") == "1"

import m8_vllm_paged as m8
import m9_captured_paged as m9cap

MP = MS = SVC = None
TOK = CFG = None
DEC = None
lock = threading.Lock()

# in-memory latency metrics
METRICS = {
    "arm": "CP-captured-paged", "model": MODEL_DIR, "rebuild_fallback": REBUILD,
    "requests": 0, "total_gen_tokens": 0,
    "decode_ms_per_tok": [], "prefill_ms_per_tok": [], "e2e_seconds": [],
    "prefill_prompt_tokens": [], "errors": 0,
}


def dump_metrics(*_a):
    d = METRICS["decode_ms_per_tok"]
    dec_sorted = sorted(d)
    p50 = dec_sorted[len(dec_sorted) // 2] if d else None
    p90 = dec_sorted[int(len(dec_sorted) * 0.9)] if d else None
    pre = METRICS["prefill_ms_per_tok"]
    pre_mean = (sum(pre) / len(pre)) if pre else None
    out = {
        "arm": METRICS["arm"], "model": METRICS["model"],
        "rebuild_fallback": REBUILD,
        "request_count": METRICS["requests"],
        "total_gen_tokens": METRICS["total_gen_tokens"],
        "decode_ms_per_tok_p50": p50, "decode_ms_per_tok_p90": p90,
        "decode_ms_per_tok_mean": (sum(d) / len(d)) if d else None,
        "prefill_ms_per_tok_mean": pre_mean,
        "prefill_prompt_tokens_total": sum(METRICS["prefill_prompt_tokens"]),
        "e2e_seconds": METRICS["e2e_seconds"],
        "e2e_seconds_mean": (sum(METRICS["e2e_seconds"]) / len(METRICS["e2e_seconds"]))
                            if METRICS["e2e_seconds"] else None,
        "errors": METRICS["errors"],
        "all_decode_ms_per_tok": d,
        "dumped_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        os.makedirs(os.path.dirname(LAT_OUT), exist_ok=True)
        json.dump(out, open(LAT_OUT, "w"), indent=1)
        print(f"[eval8b-CP] latency JSON -> {LAT_OUT}: {out['request_count']} reqs, "
              f"{out['total_gen_tokens']} tok, decode p50={p50} p90={p90} ms/tok", flush=True)
    except Exception as e:
        print(f"[eval8b-CP] latency dump FAILED: {e}", flush=True)


signal.signal(signal.SIGTERM, lambda *a: (dump_metrics(), sys.exit(0)))
atexit.register(dump_metrics)


def build_arm_cp():
    global MP, MS, SVC, TOK, CFG, DEC
    t0 = time.perf_counter()
    MP, MS, SVC, TOK, CFG, engine = m8.build_all(MODEL_DIR, pool_source="shim")
    if REBUILD:
        DEC = None
        print("[eval8b-CP] rebuild-fallback mode: per-request decoder rebuild", flush=True)
    else:
        DEC = m9cap.CapturedPagedDecoder(MP, SVC, device_index=IDX)
        DEC.capture()
        import torch as _t
        _t.cuda.synchronize()
        print(f"[eval8b-CP] decoder captured once at startup "
              f"(partial={DEC.partial}, segments={len(DEC.capture_names())})", flush=True)
    print(f"[eval8b-CP] model+capture build {time.perf_counter()-t0:.0f}s", flush=True)


EOS_IDS = {151645, 151643}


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
            self._json(200, {"status": "ok", "arm": "CP"})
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
        with lock:
            t0 = time.perf_counter()
            try:
                text, ntok, stats = self._generate(prompt, max_new)
            except Exception as e:
                METRICS["errors"] += 1
                import traceback
                traceback.print_exc()
                self._json(500, {"error": str(e)})
                return
            dt = time.perf_counter() - t0
        METRICS["e2e_seconds"].append(dt)
        print(f"[eval8b-CP] gen {ntok} tok in {dt:.1f}s "
              f"(decode {stats['decode_ms_per_tok']:.2f} ms/tok, "
              f"prefill {stats['prefill_ms_per_tok']:.2f} ms/tok)", flush=True)
        resp = {
            "id": rid, "object": "chat.completion", "created": int(time.time()),
            "model": req.get("model", "qwen3-8b-legCP-paged"),
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": text},
                         "text": text, "finish_reason": "length"}],
            "usage": {"prompt_tokens": stats["prompt_tokens"],
                      "completion_tokens": ntok, "total_tokens": ntok},
        }
        self._json(200, resp)

    def _generate(self, prompt, max_new):
        import torch as _t
        import contextlib
        ids = TOK(prompt)["input_ids"]
        ptoks = len(ids)
        req = f"req-{time.time_ns()}"
        # NOTE: capture-once mode — per gm83 the SAME captured decoder serves
        # sequential requests with register/prefill/step/release per request.
        dec = DEC if not REBUILD else None

        def build_decoder():
            d = m9cap.CapturedPagedDecoder(MP, SVC, device_index=IDX)
            d.capture()
            _t.cuda.synchronize()
            return d

        if REBUILD:
            t_cap = time.perf_counter()
            dec = build_decoder()
            cap_s = time.perf_counter() - t_cap
        else:
            cap_s = 0.0

        t_p = time.perf_counter()
        SVC.register(req)
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            nxt = m8.greedy_step(MP, SVC, req, _t.tensor(ids, dtype=_t.int64), 0)
        _t.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_p) * 1000.0
        nxt_i = int(nxt.argmax(-1))

        text = []
        t_dec = time.perf_counter()
        nsteps = 0
        for _ in range(max_new):
            with contextlib.redirect_stdout(open(os.devnull, "w")):
                lg = dec.step(req, nxt_i)
            _t.cuda.synchronize()
            nxt_i = int(lg.argmax(-1))
            nsteps += 1
            if nxt_i == TOK.eos_token_id or nxt_i in EOS_IDS:
                break
            text.append(TOK.decode([nxt_i]))
        dec_ms_total = (time.perf_counter() - t_dec) * 1000.0
        SVC.release(req)
        if REBUILD:
            del dec
            import gc
            gc.collect()
            _t.cuda.empty_cache()

        METRICS["requests"] += 1
        METRICS["total_gen_tokens"] += len(text)
        if nsteps:
            METRICS["decode_ms_per_tok"].append(round(dec_ms_total / nsteps, 4))
        if ptoks:
            METRICS["prefill_ms_per_tok"].append(round(prefill_ms / ptoks, 4))
            METRICS["prefill_prompt_tokens"].append(ptoks)
        if REBUILD and cap_s:
            print(f"[eval8b-CP] rebuild capture {cap_s:.1f}s", flush=True)
        stats = {"prompt_tokens": ptoks,
                 "decode_ms_per_tok": round(dec_ms_total / nsteps, 4) if nsteps else 0.0,
                 "prefill_ms_per_tok": round(prefill_ms / ptoks, 4) if ptoks else 0.0}
        return "".join(text), len(text), stats


if __name__ == "__main__":
    t0 = time.perf_counter()
    build_arm_cp()
    print(f"[eval8b-CP] ready in {time.perf_counter()-t0:.0f}s, port {PORT}", flush=True)
    srv = HTTPServer(("127.0.0.1", PORT), Handler)   # single-threaded: ic device context is thread-local
    srv.serve_forever()
