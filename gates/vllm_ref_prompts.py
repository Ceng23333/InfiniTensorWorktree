#!/usr/bin/env python3
"""Greedy reference collector for the 235B: fixed prompt set -> outputs JSON. Usage: vllm_ref_prompts.py <url> <out.json> [max_tokens=48]
Also prints a one-line quality heuristic per prompt (repetition ratio) so garbage is visible without a reference."""
import json, sys, time, urllib.request
url, out = sys.argv[1], sys.argv[2]; mt = int(sys.argv[3]) if len(sys.argv) > 3 else 48
PROMPTS = [
    "Briefly explain why the sky is blue during the day.",
    "Write a Python function that returns the n-th Fibonacci number using memoization.",
    "What is the capital of Australia, and why is it not Sydney?",
    "Summarize the plot of Hamlet in three sentences.",
    "Solve: if 3x + 7 = 22, what is x?",
    "List three renewable energy sources and one drawback of each.",
    "Translate 'Good morning, how are you?' into French and Japanese.",
    "Explain the difference between TCP and UDP in two sentences.",
    "Give a regex that matches an IPv4 address and explain it briefly.",
    "Why does ice float on water? Answer in one paragraph.",
]
def chat(p):
    body = json.dumps({"model": "Qwen3-235B-A22B-Instruct-2507", "messages": [{"role": "user", "content": p}], "max_tokens": mt, "temperature": 0}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=900).read().decode())
    return d["choices"][0]["message"]["content"] or "", time.time() - t0, (d.get("usage") or {}).get("completion_tokens")
res = []
for i, p in enumerate(PROMPTS):
    try:
        txt, dt, n = chat(p)
        toks = txt.split(); rep = 1 - len(set(toks)) / max(1, len(toks))
        res.append({"i": i, "prompt": p, "text": txt, "lat": round(dt, 2), "out_tokens": n, "rep_ratio": round(rep, 3)})
        print(f"[{i}] {dt:.1f}s {n} tok rep={rep:.2f} | {txt[:80]!r}", flush=True)
    except Exception as e:
        res.append({"i": i, "prompt": p, "error": str(e)[:160]}); print(f"[{i}] ERROR {str(e)[:120]}", flush=True)
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
ok = [r for r in res if "text" in r]
print(f"REF-COLLECTED {len(ok)}/{len(PROMPTS)} ok; garbage-suspect (rep>0.6 or <3 words): {sum(1 for r in ok if r['rep_ratio']>0.6 or len(r['text'].split())<3)}")

