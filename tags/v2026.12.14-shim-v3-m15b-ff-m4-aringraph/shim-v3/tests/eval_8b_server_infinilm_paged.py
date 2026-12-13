"""OpenAI-compatible eval server — arm BP: InfiniLM NATIVE PAGED engine (M9, TP1).

Usage: eval_8b_server_infinilm_paged.py <port>

Mirrors tests/eval_8b_server_paged.py (arm CP) HTTP surface: /v1/chat/completions,
/v1/completions, GET /health; greedy n=1 (top_k=1), one lock (ic context is
thread-local), latency JSON dumped on SIGTERM/at exit.

Engine (built ONCE at startup):
  InferEngine(model_path, device=ic.device("mars",0), DistConfig(1),
              cache_config=PagedKVCacheConfig(num_blocks, block_size=256, max_batch_size=1),
              enable_graph_compiling=False)
  -> load_model_state_dict_by_file(engine, model_path, dtype=engine.dtype)
Per request (under lock): engine.generate(input_ids=[1,T], GenerationConfig(
  max_new_tokens, top_k=1 greedy), stop_on_eos with Qwen3 EOS ids).

Timing: _infinilm.InferEngine.__call__ is wrapped with a host-side timer
(cuda-synced) so prefill (iteration 0) and decode (iterations 1..n-1) are
separated honestly. Latency JSON
$EVAL_INFINILM_PAGED_LATENCY_OUT (default artifacts/m9/es_infinilm_paged_latency.json):
request count, per-request e2e, decode ms/tok p50/p90/mean (engine-step timed),
prefill ms/tok mean, errors.

Greedy only. Teardown noise at exit is normal (results-before-exit).
"""
import atexit
import json
import os
import signal
import sys
import threading
import time

import numpy as np
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = int(sys.argv[1])
WORKTREE = sys.argv[2] if len(sys.argv) > 2 else os.environ.get(
    "V", "/private/zenghua/worktrees-xstream-20261207/shim-v3")
MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
IDX = 0
MAX_PROMPT = int(os.environ.get("EVAL_MAX_LEN", "2048"))
MAX_NEW_CAP = int(os.environ.get("EVAL_MAX_NEW", "512"))
NB = int(os.environ.get("EVAL_PAGED_NUM_BLOCKS", "64"))
# P-parallel leg: max_batch_size knob (default 1 == P=1 fiducial behavior).
# NOTE (F-M9-19a): InferEngine.generate() accepts [B, T] batches only with
# UNIFORM shapes (single initial_seqlen, position_ids = range * batch_size,
# uniform block tables) and stops on EOS only when initial_batch_size == 1
# (infer_engine.py:587,792) — so real variable-length eval traffic cannot be
# batched without padding corruption. This env raises max_batch_size for
# engine-level admission, but the honest P>1 path here stays serialized:
# single-threaded HTTPServer + one lock = effective_parallel=1 (recorded in
# notes/P-PARALLEL-20261209.md).
MAX_BATCH = int(os.environ.get("EVAL_PAGED_MAX_BATCH", "1"))
BP_TP = int(os.environ.get("BP_TP", "1"))
# M11: production-config pass-through — graph compiling was hardcoded OFF
# (F-M9-24 shape); BP_ENABLE_GRAPH=1 now matches the production entry's
# --enable-graph. Default "0" = shipped behavior, byte-identical when unset.
ENABLE_GRAPH = os.environ.get("BP_ENABLE_GRAPH", "0") == "1"
BP_DEVICE_IDS = [int(x) for x in os.environ.get("BP_DEVICE_IDS", "").split(",") if x != ""]
if BP_TP > 1 and len(BP_DEVICE_IDS) != BP_TP:
    BP_DEVICE_IDS = list(range(BP_TP))
os.environ.setdefault("HCCL_SOCKET_IFNAME", os.environ.get("BP_HCCL_IFNAME", "eth0"))
BS = int(os.environ.get("EVAL_PAGED_BLOCK_SIZE", "256"))
LAT_OUT = os.environ.get("EVAL_INFINILM_PAGED_LATENCY_OUT",
                         os.path.join(WORKTREE, "artifacts/m9/es_infinilm_paged_latency.json"))

os.environ.setdefault("INFINILM_MARS_GEMM_BACKEND", "infiniops")

import torch as _t
import infinicore as ic
from infinilm.infer_engine import InferEngine, GenerationConfig
from infinilm.cache.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.modeling_utils import load_model_state_dict_by_file

ENGINE = None
TOK = None
lock = threading.Lock()

METRICS = {
    "arm": "BP-infinilm-native-paged", "bp_tp": BP_TP, "bp_device_ids": BP_DEVICE_IDS, "model": MODEL_DIR,
    "engine_args": {"tp": 1, "num_blocks": NB, "block_size": BS,
                    "max_batch_size": MAX_BATCH,
                    "enable_graph_compiling": ENABLE_GRAPH, "attention_backend": "default",
                    "decode_only_workaround": os.environ.get("BP_DECODE_ONLY", "0") == "1"},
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
        "engine_args": METRICS["engine_args"],
        "request_count": METRICS["requests"],
        "total_gen_tokens": METRICS["total_gen_tokens"],
        "decode_ms_per_tok_p50": p50, "decode_ms_per_tok_p90": p90,
        "decode_ms_per_tok_mean": (sum(d) / len(d)) if d else None,
        "prefill_ms_per_tok_mean": (sum(pre) / len(pre)) if pre else None,
        "prefill_prompt_tokens_total": sum(METRICS["prefill_prompt_tokens"]),
        "e2e_seconds": METRICS["e2e_seconds"],
        "e2e_seconds_mean": (sum(METRICS["e2e_seconds"]) / len(METRICS["e2e_seconds"]))
                            if METRICS["e2e_seconds"] else None,
        "timing_note": "host wall-clock (cuda sync via engine): decode ms/tok = "
                       "(full-generate e2e - max_new_tokens=1 probe e2e) / n_gen_tokens; "
                       "prefill ms/tok = probe e2e / prompt_tokens. The prefill probe "
                       "doubles prefill work per request (offline API has no per-step "
                       "timings; wrapping _infinilm.InferEngine.__call__ does NOT catch "
                       "the C++ tp_call slot, so host probes are used).",
        "errors": METRICS["errors"],
        "all_decode_ms_per_tok": d,
        "dumped_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        os.makedirs(os.path.dirname(LAT_OUT), exist_ok=True)
        json.dump(out, open(LAT_OUT, "w"), indent=1)
        print(f"[eval8b-BP] latency JSON -> {LAT_OUT}: {out['request_count']} reqs, "
              f"{out['total_gen_tokens']} tok, decode p50={p50} p90={p90} ms/tok", flush=True)
    except Exception as e:
        print(f"[eval8b-BP] latency dump FAILED: {e}", flush=True)


signal.signal(signal.SIGTERM, lambda *a: (dump_metrics(), sys.exit(0)))
atexit.register(dump_metrics)

EOS_IDS = [151645, 151643]

DECODE_ONLY = os.environ.get("BP_DECODE_ONLY", "0") == "1"

import ctypes as _ctypes


def _argmax_bf16(t):
    """Argmax over a bf16 logits tensor (numpy has no bf16): copy to host,
    reinterpret uint16 -> uint32 << 16 -> float32."""
    t = t.to(ic.device("cpu"))
    n = t.numel()
    buf = (_ctypes.c_uint16 * n).from_address(t.data_ptr())
    raw = np.ctypeslib.as_array(buf).astype(np.uint32) << 16
    return int(np.argmax(raw.view(np.float32).astype(np.float64)))


def _generate_decode_only(ids, max_new):
    """F-M9-8a decode-only workaround: ingest the prompt ONE token per
    engine step via forward_raw so every step routes to the (bitwise-correct)
    mha_kvcache_ decode branch; the broken paged mha_varlen prefill kernel is
    never exercised. Prefill is decode-class per token (pathological) -- this is
    documented in notes/EVALSCOPE-PAGED-8B-20261209.md.
    Greedy only (argmax). Returns (text, n_gen_toks, stats)."""
    T = len(ids)
    total = T + min(max_new, MAX_NEW_CAP)
    max_blocks = (total + BS - 1) // BS
    bt = ic.from_list([list(range(max_blocks))], dtype=ic.int32)

    def _step(tok, pos):
        out = ENGINE.forward_raw(
            input_ids=ic.from_list([[tok]], dtype=ic.int64),
            position_ids=ic.from_list([pos], dtype=ic.int64),
            past_kv_lengths=ic.from_list([pos], dtype=ic.int32),
            total_kv_lengths=ic.from_list([pos + 1], dtype=ic.int32),
            input_offsets=ic.from_list([0, 1], dtype=ic.int32),
            cu_seqlens=ic.from_list([0, 1], dtype=ic.int32),
            block_tables=bt,
            slot_mapping=ic.from_list([pos], dtype=ic.int64),
            temperature=1.0, top_k=1, top_p=1.0)
        return _argmax_bf16(out["logits"])

    t0 = time.perf_counter()
    nxt = None
    for i in range(T):
        nxt = _step(ids[i], i)
    prefill_s = time.perf_counter() - t0
    t_dec0 = time.perf_counter()
    toks = [nxt]
    for _ in range(min(max_new, MAX_NEW_CAP) - 1):
        if nxt in (151645, 151643, TOK.eos_token_id):
            break
        nxt = _step(nxt, T + len(toks) - 1)
        toks.append(nxt)
    e2e = time.perf_counter() - t0
    dec_s = time.perf_counter() - t_dec0

    gen_toks = [t for t in toks if t not in (151645, 151643, TOK.eos_token_id)]
    text = TOK.decode(gen_toks)
    dms = (dec_s / max(len(toks), 1) * 1000.0)
    pms = (prefill_s / T * 1000.0) if T else 0.0
    METRICS["requests"] += 1
    METRICS["total_gen_tokens"] += len(gen_toks)
    METRICS["decode_ms_per_tok"].append(round(dms, 4))
    if T:
        METRICS["prefill_ms_per_tok"].append(round(pms, 4))
        METRICS["prefill_prompt_tokens"].append(T)
    METRICS["e2e_seconds"].append(round(e2e, 3))
    stats = {"prompt_tokens": T, "decode_ms_per_tok": round(dms, 4),
             "prefill_ms_per_tok": round(pms, 4)}
    return text, len(gen_toks), stats



def build_arm_bp():
    global ENGINE, TOK
    t0 = time.perf_counter()
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained(MODEL_DIR)
    if BP_TP == 1:
        DIST = DistConfig(1)
    else:
        DIST = DistConfig(tp_device_ids=BP_DEVICE_IDS)  # size implied by ids
    ENGINE = InferEngine(
        model_path=MODEL_DIR,
        device=ic.device("mars", BP_DEVICE_IDS[0] if BP_TP > 1 else IDX),
        distributed_config=DIST,
        cache_config=PagedKVCacheConfig(num_blocks=NB, block_size=BS, max_batch_size=MAX_BATCH),
        enable_graph_compiling=ENABLE_GRAPH,
        attention_backend="default",
    )
    load_model_state_dict_by_file(ENGINE, MODEL_DIR, dtype=ENGINE.dtype)
    ic.sync_device()
    # warmup (drains any first-call lazy init, and sanity-checks the paged path)
    text, ntok, _ = _generate("1+1=", 4)
    _t.cuda.synchronize()
    print(f"[eval8b-BP] warmup gen {ntok} tok: {text!r}", flush=True)
    METRICS["requests"] = 0
    METRICS["decode_ms_per_tok"].clear()
    METRICS["prefill_ms_per_tok"].clear()
    METRICS["e2e_seconds"].clear()
    METRICS["prefill_prompt_tokens"].clear()
    METRICS["total_gen_tokens"] = 0
    print(f"[eval8b-BP] engine+weights ready {time.perf_counter()-t0:.0f}s "
          f"(paged blocks={NB} bs={BS})", flush=True)


def _generate(prompt, max_new):
    ids = TOK(prompt)["input_ids"][:MAX_PROMPT]
    ptoks = len(ids)
    if DECODE_ONLY:
        return _generate_decode_only(ids, max_new)
    gc1 = GenerationConfig(max_new_tokens=1, temperature=1.0, top_k=1, top_p=1.0,
                           eos_token_id=EOS_IDS, stop_on_eos=True)
    # 1) prefill-only probe
    tp0 = time.perf_counter()
    ENGINE.generate(input_ids=ic.from_torch(_t.tensor([ids], dtype=_t.int64)),
                    generation_config=gc1)
    prefill_s = time.perf_counter() - tp0
    # 2) full generate
    gc = GenerationConfig(max_new_tokens=min(max_new, MAX_NEW_CAP),
                          temperature=1.0, top_k=1, top_p=1.0,
                          eos_token_id=EOS_IDS, stop_on_eos=True)
    t0 = time.perf_counter()
    out_ids = ENGINE.generate(input_ids=ic.from_torch(_t.tensor([ids], dtype=_t.int64)),
                              generation_config=gc)
    e2e = time.perf_counter() - t0
    toks = [int(t.to_numpy()[0]) for t in out_ids]
    gen_toks = [t for t in toks if t not in (151645, 151643, TOK.eos_token_id)]
    text = TOK.decode(gen_toks)
    nsteps = max(len(toks) - 1, 1)
    dms = ((e2e - prefill_s) / nsteps * 1000.0)
    pms = (prefill_s / ptoks * 1000.0) if ptoks else 0.0
    METRICS["requests"] += 1
    METRICS["total_gen_tokens"] += len(gen_toks)
    if nsteps > 0:
        METRICS["decode_ms_per_tok"].append(round(dms, 4))
    if ptoks:
        METRICS["prefill_ms_per_tok"].append(round(pms, 4))
        METRICS["prefill_prompt_tokens"].append(ptoks)
    METRICS["e2e_seconds"].append(round(e2e, 3))
    stats = {"prompt_tokens": ptoks, "decode_ms_per_tok": round(dms, 4),
             "prefill_ms_per_tok": round(pms, 4)}
    return text, len(gen_toks), stats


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
            self._json(200, {"status": "ok", "arm": "BP"})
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
        print(f"[eval8b-BP] gen {ntok} tok in {dt:.1f}s "
              f"(decode {stats['decode_ms_per_tok']:.2f} ms/tok, "
              f"prefill {stats['prefill_ms_per_tok']:.2f} ms/tok)", flush=True)
        resp = {
            "id": rid, "object": "chat.completion", "created": int(time.time()),
            "model": req.get("model", "qwen3-8b-legBP-infinilm-paged"),
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": text},
                         "text": text, "finish_reason": "length"}],
            "usage": {"prompt_tokens": stats["prompt_tokens"],
                      "completion_tokens": ntok, "total_tokens": ntok},
        }
        self._json(200, resp)


if __name__ == "__main__":
    t0 = time.perf_counter()
    build_arm_bp()
    print(f"[eval8b-BP] ready in {time.perf_counter()-t0:.0f}s, port {PORT}", flush=True)
    srv = HTTPServer(("127.0.0.1", PORT), Handler)   # single-threaded: ic device context is thread-local
    srv.serve_forever()
