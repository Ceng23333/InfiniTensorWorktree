#!/bin/bash
# Native reference with long timeout + byte accumulation.
sudo -n docker exec c610-m3-native bash -lc "timeout 500 python3 - <<'PYEOF'
import http.client, json, time
conn = http.client.HTTPConnection('127.0.0.1', 18042, timeout=480)
body = json.dumps({'model': 'minicpm5.16a3.v0314-st', 'stream': True,
                   'temperature': 0, 'max_tokens': 48,
                   'messages': [{'role': 'user', 'content': 'Q: What is the capital of France? A:'}]})
t0 = time.time()
conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
resp = conn.getresponse()
buf = b''
n = 0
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
            buf += d.encode('utf-8')
            n += 1
            if n <= 3:
                print(f'chunk {n} @ {time.time()-t0:.0f}s', flush=True)
    except Exception:
        pass
print('NATIVE-OUT:', buf.decode('utf-8', 'replace')[:300])
print('chunks:', n, 'elapsed:', round(time.time()-t0, 1))
PYEOF"
