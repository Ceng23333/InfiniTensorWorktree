#!/bin/bash
# vLLM raw completion on the EXACT 15-token template (no think tokens fed).
sudo -n docker exec c610-m3-oracle bash -lc "timeout 300 python3 - <<'PYEOF'
import http.client, json
ids = [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581, 111381,
       47, 130073, 130072, 130071]
conn = http.client.HTTPConnection('127.0.0.1', 18191, timeout=280)
body = json.dumps({'model': 'MiniCPM5-16A3', 'stream': False,
                   'temperature': 0, 'max_tokens': 8, 'logprobs': 5,
                   'prompt': 'x',
                   'prompt_token_ids': ids})
conn.request('POST', '/v1/completions', body, {'Content-Type': 'application/json'})
resp = conn.getresponse()
raw = resp.read().decode('utf-8', 'replace')
try:
    d = json.loads(raw)
    ch = d['choices'][0]
    print('VLLM15-TEXT:', repr(ch['text'][:80]))
    tops = ch['logprobs']['top_logprobs']
    print('VLLM15-FIRST-TOP5:', [(k, round(v, 2)) for k, v in list((tops[0] or {}).items())[:5]])
except Exception:
    print('RAW:', raw[:400])
print('ORACLE-DONE')
PYEOF"
echo ===APPEND-SITE===
IL=/home/admin01/workspace_c610/shim-freeze-20261214/refined/repo/InfiniLM/python
grep -n -e thinking -e 8 -e 9 $IL/infinilm/llm/llm.py | grep -i -e think -e append | head -6
grep -rn "enable_thinking" $IL/infinilm/llm/llm.py | head -6