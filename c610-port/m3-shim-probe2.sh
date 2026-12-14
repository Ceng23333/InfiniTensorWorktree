#!/bin/bash
# Shim coherence probe, BOTH oracle prompts, byte accumulation (port 8897).
sudo -n docker exec c610-m3-boot bash -lc "timeout 560 python3 - <<'PYEOF'
import http.client, json
def ask(q, mx=64):
    conn = http.client.HTTPConnection('127.0.0.1', 8897, timeout=540)
    body = json.dumps({'model': 'minicpm5.16a3.v0314-st', 'stream': True,
                       'temperature': 0, 'max_tokens': mx,
                       'messages': [{'role': 'user', 'content': q}]})
    conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
    resp = conn.getresponse()
    buf = b''
    for line in resp:
        line = line.decode('utf-8', 'replace').strip()
        if not line.startswith('data:'):
            continue
        p = line[5:].strip()
        if p == '[DONE]':
            break
        try:
            d = json.loads(p)['choices'][0]['delta'].get('content', '')
            if d:
                buf += d.encode('utf-8', 'surrogatepass')
        except Exception:
            pass
    return buf
for q in ['Q: What is the capital of France? A:', 'Q: What is 15 + 27? A:']:
    b = ask(q)
    print('PROMPT:', q)
    print('SHIM-OUT:', b.decode('utf-8', 'replace')[:300])
    print('SHIM-HEX-HEAD:', b[:24].hex())
PYEOF"