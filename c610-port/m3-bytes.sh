#!/bin/bash
# Shim completion with BYTE accumulation (fix multibyte delta splits).
sudo -n docker exec c610-m3-boot bash -lc "timeout 280 python3 - <<'PYEOF'
import http.client, json
conn = http.client.HTTPConnection('127.0.0.1', 8897, timeout=260)
body = json.dumps({'model': 'minicpm5.16a3.v0314-st', 'stream': True,
                   'temperature': 0, 'max_tokens': 64,
                   'messages': [{'role': 'user', 'content': 'Q: What is the capital of France? A:'}]})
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
        obj = json.loads(p)
        d = obj['choices'][0]['delta'].get('content', '')
        if d:
            buf += d.encode('utf-8', 'surrogatepass')
    except Exception:
        pass
print('OUT-BYTES-DECODED:', buf.decode('utf-8', 'replace')[:400])
print('OUT-BYTES-HEX-HEAD:', buf[:48].hex())
PYEOF"
