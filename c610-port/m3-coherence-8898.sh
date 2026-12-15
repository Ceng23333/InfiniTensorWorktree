#!/bin/bash
# Coherence probe against a running minicpm5 shim (port arg, default 8898).
PORT=${1:-8898}
FX=/home/admin01/workspace_c610/shim-freeze-20261214
sudo -n docker exec c610-m3-tp1 bash -lc "source /usr/local/dlgpu/sdk/env.sh; cd /fx/refined/repo && timeout 300 python3 - <<'PYEOF'
import http.client, json
conn = http.client.HTTPConnection('127.0.0.1', $PORT, timeout=280)
body = json.dumps({'model': 'minicpm5.16a3.v0314-st', 'stream': True,
                   'temperature': 0, 'max_tokens': 64,
                   'messages': [{'role': 'user', 'content': 'Q: What is 15 + 27? A:'}]})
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
        obj = json.loads(payload)
        text += obj['choices'][0]['delta'].get('content', '')
    except Exception:
        pass
print('COMPLETION:', repr(text[:400]))
PYEOF"
