#!/bin/bash
# ANCHOR-2: patch the REAL chat serving (chat_completion/serving.py L281).
set -e
sudo -n docker exec c610-m3-oracle bash -c '
F=/usr/local/lib/python3.12/dist-packages/vllm/entrypoints/openai/chat_completion/serving.py
cp $F $F.orig-anchor 2>/dev/null || true
python3 - "$F" <<PYEOF
import sys
p = sys.argv[1]
src = open(p).read()
old = """            prompt_token_ids = self._extract_prompt_components(engine_input).token_ids"""
new = """            prompt_token_ids = self._extract_prompt_components(engine_input).token_ids
            print("[ANCHOR] chat ids =", list(prompt_token_ids)[:40], flush=True)"""
c = src.count(old)
assert c == 1, c
src = src.replace(old, new)
open(p, "w").write(src)
print("ANCHOR2-PATCHED")
PYEOF
'
sudo -n docker restart c610-m3-oracle >/dev/null
echo ORACLE-RESTARTED
for i in $(seq 1 40); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; break; fi
done
bash /tmp/r1/m3-oracle-anchor.sh >/dev/null 2>&1
echo ===ANCHOR-OUT===
grep -e ANCHOR -e TEXT: /home/admin01/workspace_c610/shim-freeze-20261214/m3_oracle_serve.log | tail -3
