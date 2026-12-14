#!/bin/bash
sudo -n docker exec c610-m3-oracle bash -lc "timeout 300 python3 - <<'PYEOF'
import http.client, json
ids = [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581, 111381,
       47, 130073, 130072, 130071]
for tag, ptxt in (('Q-PROMPT', 'Q'), ('SPACE-PROMPT', '  ')):
    conn = http.client.HTTPConnection('127.0.0.1', 18191, timeout=280)
    body = json.dumps({'model': 'MiniCPM5-16A3', 'stream': False,
                       'temperature': 0, 'max_tokens': 6, 'logprobs': 5,
                       'prompt': ptxt, 'prompt_token_ids': ids})
    conn.request('POST', '/v1/completions', body, {'Content-Type': 'application/json'})
    resp = conn.getresponse()
    d = json.loads(resp.read().decode('utf-8', 'replace'))
    ch = d['choices'][0]
    tops = ch['logprobs']['top_logprobs']
    print(tag, repr(ch['text'][:50]), [(k, round(v, 2)) for k, v in list((tops[0] or {}).items())[:3]])
PYEOF"