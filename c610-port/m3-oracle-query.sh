#!/bin/bash
# Query the native vLLM oracle (18191): both coherence prompts, byte-accumulated.
sudo -n docker exec c610-m3-oracle bash -lc "timeout 400 python3 - <<'PYEOF'
import http.client, json
def ask(q, mx=64):
    conn = http.client.HTTPConnection('127.0.0.1', 18191, timeout=380)
    body = json.dumps({'model': 'MiniCPM5-16A3', 'stream': True,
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
    print('VLLM-ORACLE-OUT:', b.decode('utf-8', 'replace')[:300])
    print('VLLM-ORACLE-HEX-HEAD:', b[:24].hex())
PYEOF"