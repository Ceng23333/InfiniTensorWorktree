#!/usr/bin/env python3
"""Sequential latency bench: N greedy requests one after another (32 out tokens each). Reports out-tok/s and p50 latency.
Usage: bench_seq.py <url> <n> [prompt_file]   (default prompt file = amplified_prompt.txt, ~600 tokens in)
Prints one line per request and a final 'SEQ n=<n> tok/s=<x> p50=<s>' summary line."""
import json, os, sys, time, urllib.request

def main():
    url, n = sys.argv[1], int(sys.argv[2])
    prompt = open(sys.argv[3]).read().strip() if len(sys.argv) > 3 else open("/root/zenghua/qwen3-transfer/worktree/gates/amplified_prompt.txt").read().strip()
    model = os.environ.get("MODEL_NAME", "Qwen3-30B-A3B-Instruct-2507")  # vLLM validates; InfiniLM ignores
    lats, toks, fails = [], 0, 0
    for i in range(n):
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 32, "temperature": 0}).encode()
        req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            data = json.loads(urllib.request.urlopen(req, timeout=900).read().decode())
            dt = time.time() - t0; out = (data.get("usage") or {}).get("completion_tokens") or 0
            lats.append(dt); toks += out
            print(f"[{i}] {dt:.2f}s out={out} in={(data.get('usage') or {}).get('prompt_tokens')} '{(data['choices'][0]['message']['content'] or '')[:60]}'", flush=True)
        except Exception as e:
            fails += 1; print(f"[{i}] FAIL {str(e)[:120]}", flush=True)
    wall = sum(lats)
    print(f"SEQ n={n} ok={len(lats)} fails={fails} tok/s={toks / wall if wall else 0:.1f} p50={sorted(lats)[len(lats)//2] if lats else 0:.2f}s in_tok={(data.get('usage') or {}).get('prompt_tokens') if lats else '?'}")

if __name__ == "__main__":
    main()
