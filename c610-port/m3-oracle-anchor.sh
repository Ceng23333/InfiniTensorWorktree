#!/bin/bash
# vLLM chat with return_token_ids ext + raw response dump (ids + logprobs).
sudo -n docker exec c610-m3-oracle bash -lc "timeout 300 python3 - <<'PYEOF'
import http.client, json
conn = http.client.HTTPConnection('127.0.0.1', 18191, timeout=280)
body = json.dumps({'model': 'MiniCPM5-16A3', 'stream': False,
                   'temperature': 0, 'max_tokens': 6,
                   'messages': [{'role': 'user', 'content': 'Q: What is the capital of France? A:'}]})
conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
resp = conn.getresponse()
raw = resp.read().decode('utf-8', 'replace')
print('STATUS:', resp.status)
try:
    d = json.loads(raw)
    ch = d['choices'][0]
    print('TEXT:', repr(ch.get('message', {}).get('content', ''))[:100])
    for k in ('token_ids', 'prompt_token_ids'):
        if k in ch:
            print(k, '=', ch[k][:24] if isinstance(ch[k], list) else ch[k])
    lp = ch.get('logprobs')
    print('LOGPROBS-KEYS:', list(lp.keys()) if isinstance(lp, dict) else type(lp).__name__)
    if isinstance(lp, dict) and lp.get('content'):
        c0 = lp['content'][0]
        print('FIRST-TOP5:', [(t['token'], round(t['logprob'], 2))
                             for t in c0.get('top_logprobs', [])[:5]])
except Exception as e:
    print('RAW:', raw[:600])
print('DONE')
PYEOF"