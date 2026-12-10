"""OpenAI-compatible eval server — arm VL: vendored mars vLLM, OFFLINE engine (M9).

Usage: eval_8b_server_vllm.py <port>

Same HTTP shell as arm CP (eval_8b_server_paged.py): /v1/chat/completions,
/v1/completions, GET /health; greedy (temperature=0), one lock, latency JSON
dumped on SIGTERM/at exit to $EVAL_VLLM_LATENCY_OUT
(default artifacts/m9/es_vllm_latency.json).

Engine: from vllm import LLM, SamplingParams — the OFFLINE pattern inside the
HTTP shell (avoids the full vLLM OpenAI service stack on this mars build).
Per request, TWO generate calls under the lock:
  1) prefill probe: SamplingParams(max_tokens=1) — timed, gives prefill ms/tok
  2) full generate: SamplingParams(temperature=0, max_tokens=max_new)
decode ms/tok = (full e2e - prefill probe e2e) / n_gen_tokens (host estimate;
vLLM's offline API exposes no per-step timings). Prefill runs twice per request
(discard probe output) — cost is one extra prefill, noted in methodology.

Greedy only. Teardown noise at exit is normal.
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
MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
LAT_OUT = os.environ.get("EVAL_VLLM_LATENCY_OUT",
                         os.path.join(WORKTREE, "artifacts/m9/es_vllm_latency.json"))
VLLM_ARGS = json.loads(os.environ.get(
    "EVAL_VLLM_ARGS",
    json.dumps({"tensor_parallel_size": 1, "dtype": "bfloat16",
                "enforce_eager": True, "gpu_memory_utilization": 0.85,
                "max_model_len": 4096})))

lock = threading.Lock()
LLM = None
TOK = None

METRICS = {
    "arm": "VL-vllm-offline", "model": MODEL_DIR, "vllm_args": VLLM_ARGS,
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
    out = {
        "arm": METRICS["arm"], "model": METRICS["model"],
        "vllm_args": METRICS["vllm_args"],
        "request_count": METRICS["requests"],
        "total_gen_tokens": METRICS["total_gen_tokens"],
        "decode_ms_per_tok_p50": p50, "decode_ms_per_tok_p90": p90,
        "decode_ms_per_tok_mean": (sum(d) / len(d)) if d else None,
        "prefill_ms_per_tok_mean": (sum(pre) / len(pre)) if pre else None,
        "prefill_prompt_tokens_total": sum(METRICS["prefill_prompt_tokens"]),
        "e2e_seconds": METRICS["e2e_seconds"],
        "e2e_seconds_mean": (sum(METRICS["e2e_seconds"]) / len(METRICS["e2e_seconds"]))
                            if METRICS["e2e_seconds"] else None,
        "timing_note": "decode ms/tok = (full-generate e2e - max_tokens=1 probe e2e) "
                       "/ n_gen_tokens (host wall-clock; vLLM offline API has no "
                       "per-step timings). Prefill probe doubles prefill work per "
                       "request. vLLM may batch internally per call (n=1 here).",
        "errors": METRICS["errors"],
        "all_decode_ms_per_tok": d,
        "dumped_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        os.makedirs(os.path.dirname(LAT_OUT), exist_ok=True)
        json.dump(out, open(LAT_OUT, "w"), indent=1)
        print(f"[eval8b-VL] latency JSON -> {LAT_OUT}: {out['request_count']} reqs, "
              f"{out['total_gen_tokens']} tok, decode p50={p50} p90={p90} ms/tok", flush=True)
    except Exception as e:
        print(f"[eval8b-VL] latency dump FAILED: {e}", flush=True)


signal.signal(signal.SIGTERM, lambda *a: (dump_metrics(), sys.exit(0)))
atexit.register(dump_metrics)


def build_arm_vl():
    global LLM, TOK
    t0 = time.perf_counter()
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained(MODEL_DIR)
    from vllm import LLM as _LLM
    LLM = _LLM(model=MODEL_DIR, **VLLM_ARGS)
    # warmup
    from vllm import SamplingParams
    out = LLM.generate(["1+1="], SamplingParams(temperature=0, max_tokens=4), use_tqdm=False)
    print(f"[eval8b-VL] warmup: {out[0].outputs[0].text!r}", flush=True)
    METRICS["requests"] = 0
    METRICS["decode_ms_per_tok"].clear()
    METRICS["prefill_ms_per_tok"].clear()
    METRICS["e2e_seconds"].clear()
    METRICS["prefill_prompt_tokens"].clear()
    METRICS["total_gen_tokens"] = 0
    print(f"[eval8b-VL] vllm offline engine ready {time.perf_counter()-t0:.0f}s "
          f"(args={VLLM_ARGS})", flush=True)


def _generate(prompt, max_new):
    from vllm import SamplingParams
    ids = TOK(prompt)["input_ids"]
    ptoks = len(ids)
    # 1) prefill-only probe
    tp0 = time.perf_counter()
    LLM.generate([prompt], SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
    prefill_s = time.perf_counter() - tp0
    # 2) full generate
    t0 = time.perf_counter()
    out = LLM.generate([prompt], SamplingParams(temperature=0, max_tokens=max_new),
                       use_tqdm=False)
    e2e = time.perf_counter() - t0
    o = out[0].outputs[0]
    ntok = len(o.token_ids)
    dms = ((e2e - prefill_s) / ntok * 1000.0) if ntok else 0.0
    pms = (prefill_s / ptoks * 1000.0) if ptoks else 0.0
    METRICS["requests"] += 1
    METRICS["total_gen_tokens"] += ntok
    if ntok:
        METRICS["decode_ms_per_tok"].append(round(dms, 4))
    if ptoks:
        METRICS["prefill_ms_per_tok"].append(round(pms, 4))
        METRICS["prefill_prompt_tokens"].append(ptoks)
    METRICS["e2e_seconds"].append(round(e2e, 3))
    stats = {"prompt_tokens": ptoks, "decode_ms_per_tok": round(dms, 4),
             "prefill_ms_per_tok": round(pms, 4)}
    return o.text, ntok, stats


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
            self._json(200, {"status": "ok", "arm": "VL"})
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
                text, ntok, stats = _generate(prompt, max_new)
            except Exception as e:
                METRICS["errors"] += 1
                import traceback
                traceback.print_exc()
                self._json(500, {"error": str(e)})
                return
            dt = time.perf_counter() - t0
        print(f"[eval8b-VL] gen {ntok} tok in {dt:.1f}s "
              f"(decode {stats['decode_ms_per_tok']:.2f} ms/tok, "
              f"prefill {stats['prefill_ms_per_tok']:.2f} ms/tok)", flush=True)
        resp = {
            "id": rid, "object": "chat.completion", "created": int(time.time()),
            "model": req.get("model", "qwen3-8b-legVL-vllm"),
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": text},
                         "text": text, "finish_reason": "length"}],
            "usage": {"prompt_tokens": stats["prompt_tokens"],
                      "completion_tokens": ntok, "total_tokens": ntok},
        }
        self._json(200, resp)


if __name__ == "__main__":
    t0 = time.perf_counter()
    build_arm_vl()
    print(f"[eval8b-VL] ready in {time.perf_counter()-t0:.0f}s, port {PORT}", flush=True)
    srv = HTTPServer(("127.0.0.1", PORT), Handler)   # single-threaded
    srv.serve_forever()
