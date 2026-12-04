#!/usr/bin/env python3
"""8x concurrent identical-prompt determinism probe. Usage: ident8.py <url> <prompt_file|-> [max_tokens=32]
Prints distinct-count and the first 60 chars of each distinct text. Exit 0 if 8/8 identical."""
import json, os, sys, threading, time, urllib.request
url, pf = sys.argv[1], sys.argv[2]
mt = int(sys.argv[3]) if len(sys.argv) > 3 else 32
prompt = "Briefly explain why the sky is blue during the day." if pf == "-" else open(pf).read().strip()
model = os.environ.get("MODEL_NAME", "Qwen3-30B-A3B-Instruct-2507")
def chat():
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": mt, "temperature": 0}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=900).read().decode())
        return d["choices"][0]["message"]["content"] or "", time.time() - t0, (d.get("usage") or {}).get("prompt_tokens")
    except Exception as e:
        return f"ERR {str(e)[:80]}", time.time() - t0, None
res = [None] * 8
ts = [threading.Thread(target=lambda i=i: res.__setitem__(i, chat())) for i in range(8)]
t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]
texts = [r[0] for r in res]
distinct = sorted(set(texts))
print(f"ident8 {url} prompt={'short' if pf=='-' else pf.split('/')[-1]} in_tok={res[0][2]} wall={time.time()-t0:.1f}s distinct={len(distinct)}/8 -> {'IDENTICAL' if len(distinct)==1 else 'DIVERGED'}")
for i, t in enumerate(distinct[:3]):
    print(f"  [{i}] x{sum(1 for x in texts if x==t)}: {t[:70]!r}")
sys.exit(0 if len(distinct) == 1 else 2)

