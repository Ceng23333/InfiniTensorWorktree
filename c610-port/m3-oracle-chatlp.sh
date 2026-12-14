#!/bin/bash
# vLLM oracle chat with logprobs (top_logprobs) — first-token distribution.
sudo -n docker exec c610-m3-oracle bash -lc "timeout 300 python3 - <<'PYEOF'
import http.client, json
conn = http.client.HTTPConnection('127.0.0.1', 18191, timeout=280)
body = json.dumps({'model': 'MiniCPM5-16A3', 'stream': False,
                   'temperature': 0, 'max_tokens': 8,
                   'logprobs': True, 'top_logprobs': 5,
                   'messages': [{'role': 'user', 'content': 'Q: What is the capital of France? A:'}]})
conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
resp = conn.getresponse()
raw = resp.read().decode('utf-8', 'replace')
try:
    d = json.loads(raw)
    ch = d['choices'][0]
    msg = ch.get('message', {}).get('content', '')
    print('VLLM-CHAT-OUT:', repr(msg[:120]))
    lp = ch.get('logprobs', {})
    tops = lp.get('top_logprobs') or []
    if tops:
        first = tops[0] or {}
        print('VLLM-FIRST-TOP5:', [(k, round(v, 2)) for k, v in list(first.items())[:5]])
except Exception as e:
    print('RAW-ERR:', repr(raw[:400]))
print('ORACLE-DONE')
PYEOF"