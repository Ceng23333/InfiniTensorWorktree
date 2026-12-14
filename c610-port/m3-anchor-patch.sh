#!/bin/bash
# ANCHOR (safe): log engine_prompts ids before request_id assignment.
set -e
sudo -n docker exec c610-m3-oracle bash -c '
F=/usr/local/lib/python3.12/dist-packages/vllm_omni/entrypoints/openai/serving_chat.py
cp $F $F.orig-anchor 2>/dev/null || true
python3 - "$F" <<PYEOF
import sys
p = sys.argv[1]
src = open(p).read()
old = """        request_id = f"chatcmpl-{self._base_request_id(raw_request, request.request_id)}\""""
new = """        for _ep in (engine_prompts or []):
            try:
                _ids = getattr(_ep, "token_ids", None)
                if _ids is None:
                    _ids = getattr(_ep, "text", None)
                print("[ANCHOR] chat ids =", list(_ids)[:40] if _ids is not None and not isinstance(_ids, str) else _ids, flush=True)
            except Exception as _e:
                print("[ANCHOR] dump failed:", _e, flush=True)
        request_id = f"chatcmpl-{self._base_request_id(raw_request, request.request_id)}\""""
c = src.count(old)
assert c == 1, c
src = src.replace(old, new)
open(p, "w").write(src)
print("ANCHOR-PATCHED")
PYEOF
'
sudo -n docker restart c610-m3-oracle >/dev/null
echo ORACLE-RESTARTED
for i in $(seq 1 40); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; break; fi
done
