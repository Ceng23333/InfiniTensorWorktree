#!/bin/bash
# M3: single 8-token request, long timeout, with GPU-util snapshots.
FX=/home/admin01/workspace_c610/shim-freeze-20261214
sudo -n docker exec c610-m3-boot bash -lc "source /usr/local/dlgpu/sdk/env.sh; cd /fx/refined/repo && timeout 600 python3 - <<'PYEOF'
import http.client, json, time
conn = http.client.HTTPConnection('127.0.0.1', 8897, timeout=560)
body = json.dumps({'model': 'minicpm5.16a3.v0314-st', 'stream': True,
                   'temperature': 0, 'max_tokens': 8,
                   'messages': [{'role': 'user', 'content': 'Q: 15 + 27 = ?'}]})
t0 = time.time()
conn.request('POST', '/v1/chat/completions', body,
             {'Content-Type': 'application/json'})
resp = conn.getresponse()
text = ''
n = 0
for line in resp:
    line = line.decode('utf-8', 'replace').strip()
    if not line.startswith('data:'):
        continue
    payload = line[5:].strip()
    if payload == '[DONE]':
        break
    try:
        obj = json.loads(payload)
        d = obj['choices'][0]['delta'].get('content', '')
        text += d
        n += 1
        print(f'tok {n} @ {time.time()-t0:.1f}s: {d!r}', flush=True)
    except Exception:
        pass
print('COMPLETION:', repr(text[:300]))
print('ELAPSED:', round(time.time() - t0, 1), 's, chunks:', n)
PYEOF" &
BGPID=$!
sleep 20; dlsmi 2>/dev/null | sed -n '12,13p' > /tmp/g1.txt; sleep 30; dlsmi 2>/dev/null | sed -n '12,13p' > /tmp/g2.txt
echo "=== gpu @20s ==="; cat /tmp/g1.txt; echo "=== gpu @50s ==="; cat /tmp/g2.txt
wait $BGPID
