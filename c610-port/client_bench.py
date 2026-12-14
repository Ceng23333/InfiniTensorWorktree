#!/usr/bin/env python3
"""Concurrent chat-completions bench client (stdlib-only) for the Qwen3-8B vLLM repro on c610.

Mirrors the wall-gate semantics recorded in campaigns/i128-output-qy-20261123/compare.json:
- `parallel` concurrent workers, `number` total requests
- one random ~PROMPT_TOKENS-token prompt per request
- exactly OUTPUT_TOKENS output tokens per request (min_tokens=max_tokens, ignore_eos)
- metrics: output_token_throughput_per_sec, ttft p50/p95, success rate

Runs INSIDE the dl-vllm container (network=host) hitting 127.0.0.1:$API_PORT.
"""
import http.client
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

API_PORT = int(os.environ.get("API_PORT", "8000"))
MODEL = os.environ.get("SERVED_MODEL_NAME", "Qwen3-8B")
PARALLEL = int(os.environ.get("PARALLEL", "64"))
NUMBER = int(os.environ.get("NUMBER", "64"))
PROMPT_TOKENS = int(os.environ.get("PROMPT_TOKENS", "128"))
OUTPUT_TOKENS = int(os.environ.get("OUTPUT_TOKENS", "128"))
OUT_JSON = os.environ.get("OUT_JSON", "/workspace/bench-result.json")
TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", "/models/Qwen3-8B")

_WORDS = (
    "the quick brown fox jumps over a lazy dog near the river bank while silver "
    "clouds drift across an open valley where distant engines hum in harmonic "
    "register and small stones remember the weight of passing seasons and maps "
    "unfold along table edges describing routes through towns whose names change "
    "with every survey while lanterns flicker against cedar walls at dusk"
).split()


def build_tokenizer():
    """Return a HF tokenizer if transformers is importable; else None."""
    try:
        from transformers import AutoTokenizer  # type: ignore

        return AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
    except Exception as e:  # pragma: no cover
        print(f"[client] tokenizer unavailable ({e!r}); prompts are word-approx", flush=True)
        return None


def make_prompt(tok):
    """Random prompt of ~PROMPT_TOKENS tokens (exact when tokenizer available)."""
    text = " ".join(random.choices(_WORDS, k=PROMPT_TOKENS * 3)) + f" #{random.randrange(1 << 30)}"
    if tok is not None:
        try:
            ids = tok.encode(text)
            if len(ids) > PROMPT_TOKENS:
                ids = ids[:PROMPT_TOKENS]
            while len(ids) < PROMPT_TOKENS:
                extra = tok.encode(" " + " ".join(random.choices(_WORDS, k=16)))
                ids = ids + extra[: PROMPT_TOKENS - len(ids)]
            return tok.decode(ids)
        except Exception:
            pass
    return text


def one_request(prompt):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": OUTPUT_TOKENS,
        "min_tokens": OUTPUT_TOKENS,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    conn = http.client.HTTPConnection("127.0.0.1", API_PORT, timeout=900)
    t0 = time.time()
    ttft_ms = None
    usage = None
    n_chunks = 0
    err = None
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(body),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err = f"http_{resp.status}:{resp.read(300)!r}"
        else:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except Exception:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    content = delta.get("content")
                    if content:
                        n_chunks += 1
                        if ttft_ms is None:
                            ttft_ms = (time.time() - t0) * 1000.0
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    finally:
        try:
            conn.close()
        except Exception:
            pass
    t1 = time.time()
    out_tokens = None
    if usage and usage.get("completion_tokens") is not None:
        out_tokens = int(usage["completion_tokens"])
    return {
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "latency_ms": round((t1 - t0) * 1000.0, 2),
        "completion_tokens": out_tokens,
        "chunks": n_chunks,
        "error": err,
    }


def percentile(values, q):
    if not values:
        return None
    vs = sorted(values)
    k = max(0, min(len(vs) - 1, math.ceil(q * len(vs)) - 1))
    return vs[k]


def main():
    print(
        f"[client] P={PARALLEL} N={NUMBER} I={PROMPT_TOKENS} O={OUTPUT_TOKENS} "
        f"model={MODEL} port={API_PORT}",
        flush=True,
    )
    tok = build_tokenizer()
    prompts = [make_prompt(tok) for _ in range(NUMBER)]

    lat_start = time.time()
    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        results = list(pool.map(one_request, prompts))
    lat_end = time.time()
    wall = lat_end - lat_start

    ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] is not None]
    errors = [r["error"] for r in results if r["error"]]
    known_tokens = [r["completion_tokens"] for r in results if r["completion_tokens"]]
    sum_out_tokens = sum(known_tokens)
    strict_ok = sum(1 for r in results if r["completion_tokens"] == OUTPUT_TOKENS)
    soft_ok = sum(1 for r in results if (r["completion_tokens"] or 0) > 0 or r["chunks"] > 0)

    summary = {
        "schema_version": "qwen3-8b-vllm-repro-client-1",
        "backend": "vllm",
        "case_id": f"Qwen3-8B__random__{PARALLEL}p{NUMBER}n__i{PROMPT_TOKENS}__o{OUTPUT_TOKENS}__bf16__tp4",
        "shape": {
            "parallel": PARALLEL,
            "number": NUMBER,
            "prompt_tokens": PROMPT_TOKENS,
            "output_tokens": OUTPUT_TOKENS,
        },
        "measured_wall": {
            "start_epoch": lat_start,
            "end_epoch": lat_end,
            "wall_sec": round(wall, 3),
        },
        "primary_metric": "output_token_throughput_per_sec",
        "output_token_throughput_per_sec": round(sum_out_tokens / wall, 4) if wall > 0 else None,
        "sum_completion_tokens": sum_out_tokens,
        "requests": NUMBER,
        "success_rate_strict": round(strict_ok / NUMBER, 4),
        "success_rate_soft": round(soft_ok / NUMBER, 4),
        "ttft_ms_p50": round(percentile(ttfts, 0.50), 2) if ttfts else None,
        "ttft_ms_p95": round(percentile(ttfts, 0.95), 2) if ttfts else None,
        "ttft_ms_max": round(max(ttfts), 2) if ttfts else None,
        "latency_ms_p50": round(percentile([r["latency_ms"] for r in results], 0.50), 2),
        "error_count": len(errors),
        "errors_sample": errors[:5],
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "requests": results}, f, indent=2)
    print("[client] summary " + json.dumps(summary), flush=True)
    ok = summary["success_rate_soft"] >= 1.0 and summary["error_count"] == 0
    print(f"[client] {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys_exit = main()
    raise SystemExit(sys_exit)
