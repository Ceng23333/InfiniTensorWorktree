import http.client
import json
import sys

prompts = ["Q: What is the capital of France? A:",
           "Q: What is 15 + 27? A:",
           "Q: Who wrote the play Hamlet? A:"]
for q in prompts:
    conn = http.client.HTTPConnection("127.0.0.1", 8897, timeout=240)
    body = json.dumps({"model": "minicpm5.16a3.v0314-st", "stream": True,
                       "temperature": 0, "max_tokens": 128,
                       "messages": [{"role": "user", "content": q}]})
    conn.request("POST", "/v1/chat/completions", body,
                 {"Content-Type": "application/json"})
    resp = conn.getresponse()
    text = ""
    for line in resp:
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        p = line[5:].strip()
        if p == "[DONE]":
            break
        try:
            text += json.loads(p)["choices"][0]["delta"].get("content", "")
        except Exception:
            pass
    print(f"PROMPT: {q!r}\n  -> {text[:300]!r}\n", flush=True)
print("HOSTPROBE-DONE")
