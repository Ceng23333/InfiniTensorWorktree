#!/usr/bin/env python
"""Streaming client probe for the PRODUCTION-entry reference legs (BP-prod /
VL-prod, 2026-12-09 leg campaign).

One OpenAI-compatible streaming client, identical accounting on both legs:
10 sequential chat completions (after 1 warmup), max_tokens forced 128
server-side ignore-eos, temperature 0. Per request: TTFT = first content
chunk, e2e wall = last chunk; decode_ms_per_tok = (e2e - ttft) / (tokens-1).
Metric = p50 over the 10 measured requests.

Emits exactly:
  ##autohelix[<leg>_decode_ms_tok=<p50>]
plus diag_* lines (not gated). Exit 0 only if sanity gates pass:
10 requests, 0 errors, 1280 generated tokens total.

Usage:
  leg_stream_probe.py --port 8821 --model <served-name> --leg BPprod \
      [--limit 10] [--max-tokens 128] [--dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl]
Output JSON: $LEG_PROBE_OUT (default /tmp/leg_probe_<leg>.json).
"""
import argparse
import json
import os
import statistics
import sys
import time

import requests

TEMPLATE = "{question}\nAnswer directly with the final numeric value only (a single number), no explanation."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--leg", type=str, required=True)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--dataset", type=str, default="/private/zenghua/evaldata/gsm8k200/default_test.jsonl")
    args = ap.parse_args()

    questions = []
    with open(args.dataset, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            questions.append(json.loads(line)["question"])
            if len(questions) >= args.limit + args.warmup:
                break
    if len(questions) < args.limit + args.warmup:
        print("PROBE_NOT_ENOUGH_QUESTIONS")
        sys.exit(1)

    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    s = requests.Session()

    # Resolve the served model name (servers may validate it strictly).
    try:
        models = s.get(f"http://127.0.0.1:{args.port}/v1/models", timeout=30).json()
        served = (models.get("data") or [{}])[0].get("id") or args.model
    except Exception:
        served = args.model
    print(f"diag_served_model={served}")

    def one(prompt, max_tokens):
        payload = {
            "model": served,
            "messages": [{"role": "user", "content": TEMPLATE.format(question=prompt)}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            # fix 2026-12-09: request server-reported usage so token counting
            # is exact completion_tokens on both production stacks (chunk
            # counting undercounts tokens with empty detokenized text).
            "stream_options": {"include_usage": True},
            # fix 2026-12-09: request-level ignore_eos. vllm serve (VL prod)
            # has no --ignore-eos CLI flag and honors this per request;
            # the BP production server uses its global --ignore-eos (True)
            # and ignores the request field. Same effective workload.
            "ignore_eos": True,
        }
        t0 = time.perf_counter()
        ttft = None
        text_len = 0
        nchunks = 0
        usage_tokens = None
        with s.post(url, json=payload, stream=True, timeout=600) as r:
            if r.status_code != 200:
                return {"error": f"http {r.status_code}: {r.text[:200]}"}
            for raw in r.iter_lines(decode_unicode=True):
                if raw is None or not raw.startswith("data:"):
                    continue
                data = raw[len("data:"):].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                usage = obj.get("usage")
                if usage and usage.get("completion_tokens"):
                    usage_tokens = int(usage["completion_tokens"])
                for ch in obj.get("choices", []):
                    delta = ch.get("delta") or {}
                    piece = delta.get("content") or ch.get("text") or ""
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        text_len += len(piece)
                        nchunks += 1
        e2e = time.perf_counter() - t0
        if ttft is None:
            return {"error": "no content chunks"}
        return {"e2e_s": e2e, "ttft_s": ttft, "chars": text_len,
                "chunks": nchunks, "usage_tokens": usage_tokens}

    # warmup (not measured)
    for q in questions[:args.warmup]:
        one(q, 16)

    rows = []
    errors = 0
    for q in questions[args.warmup:]:
        r = one(q, args.max_tokens)
        if "error" in r:
            errors += 1
            rows.append({"error": r["error"]})
            continue
        tokens = r["usage_tokens"] if r["usage_tokens"] else r["chunks"]
        decode_ms = (r["e2e_s"] - r["ttft_s"]) * 1000.0
        rows.append({
            "tokens": tokens,
            "decode_ms_per_tok": decode_ms / max(1, tokens - 1),
            "e2e_s": r["e2e_s"], "ttft_s": r["ttft_s"], "chars": r["chars"],
        })

    good = [x for x in rows if "error" not in x]
    total_tokens = sum(x["tokens"] for x in good)
    expected = args.limit * args.max_tokens
    p50 = statistics.median([x["decode_ms_per_tok"] for x in good]) if good else None

    out = {
        "schema": "leg-prod-probe-1",
        "leg": args.leg,
        "port": args.port,
        "requests": len(rows),
        "errors": errors,
        "total_tokens": total_tokens,
        "expected_tokens": expected,
        "decode_ms_per_tok_p50": p50,
        "rows": rows,
    }
    out_path = os.environ.get("LEG_PROBE_OUT", f"/tmp/leg_probe_{args.leg}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)

    print(f"diag_requests={len(rows)}")
    print(f"diag_errors={errors}")
    print(f"diag_total_tokens={total_tokens}")
    if len(rows) != args.limit or errors != 0 or total_tokens != expected or not p50:
        print("PROBE_SANITY_FAIL")
        sys.exit(1)
    print(f"##autohelix[{args.leg}_decode_ms_tok={p50:.4f}]")
    sys.exit(0)


if __name__ == "__main__":
    main()
