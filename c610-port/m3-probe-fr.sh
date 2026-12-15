#!/bin/bash
# France-prompt probe (the anchored 15-token input) against c610-m3-boot:8897.
sudo -n docker exec c610-m3-boot bash -lc "source /usr/local/dlgpu/sdk/env.sh; cd /fx/refined/repo && timeout 300 python3 - <<'PYEOF'
import http.client, json
conn = http.client.HTTPConnection('127.0.0.1', 8897, timeout=280)
body = json.dumps({'model': 'minicpm5.16a3.v0314-st', 'stream': True,
                   'temperature': 0, 'max_tokens': 64,
                   'messages': [{'role': 'user', 'content': 'Q: What is the capital of France? A:'}]})
conn.request('POST', '/v1/chat/completions', body,
             {'Content-Type': 'application/json'})
resp = conn.getresponse()
text = ''
for line in resp:
    line = line.decode('utf-8', 'replace').strip()
    if not line.startswith('data:'):
        continue
    payload = line[5:].strip()
    if payload == '[DONE]':
        break
    try:
        text += json.loads(payload)['choices'][0]['delta'].get('content', '')
    except Exception:
        pass
print('COMPLETION:', repr(text[:400]))
PYEOF"
