#!/bin/bash
sudo -n docker exec c610-m3-oracle bash -lc "timeout 300 python3 - <<'PYEOF'
import http.client, json
ids = [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581, 111381,
       47, 130073, 130072, 130071, 8, 9]
conn = http.client.HTTPConnection('127.0.0.1', 18191, timeout=280)
body = json.dumps({'model': 'MiniCPM5-16A3', 'stream': False,
                   'temperature': 0, 'max_tokens': 8, 'logprobs': 5,
                   'prompt': 'x',
                   'prompt_token_ids': ids})
conn.request('POST', '/v1/completions', body, {'Content-Type': 'application/json'})
resp = conn.getresponse()
raw = resp.read().decode('utf-8', 'replace')
print('STATUS:', resp.status)
print('RAW:', raw[:800])
PYEOF"