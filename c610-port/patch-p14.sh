#!/bin/bash
# P14: IL server leaves enable_thinking undefined unless the request sets it.
# Root cause (2026-12-14, M3 debug): the server always defines enable_thinking
# (env default 0 -> False), so the minicpm5 chat template pre-appends think
# tokens ([8,9]=<think></think> or [8]=<think>). The checkpoint only works
# when it GENERATES <think> itself (15-token template): fed-think inputs
# degrade it to noise on the shim AND any native path through this server.
# CPU ground truth (m3-cpuref) matches the shim to 4 digits — the shim
# forward is correct; the convention was the defect.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
R=$FX/refined/repo
S=$R/InfiniLM/python/infinilm/server/inference_server.py
cp $S $S.orig-c610-p13
python3 - "$S" <<'PYEOF'
import sys
p = sys.argv[1]
src = open(p).read()
old = """        # MetaX showroom: Qwen3.8 defaults thinking=xhigh which makes decode
        # runs exceed smoke budgets; default off unless request/env enables.
        if "enable_thinking" not in kwargs:
            import os
            env = os.getenv("INFINI_ENABLE_THINKING", "0").strip().lower()
            kwargs["enable_thinking"] = env in ("1", "true", "yes", "on")
        return kwargs"""
new = """        # C610 port (P14, 2026-12-14): leave enable_thinking UNDEFINED unless
        # the request explicitly provides it. The minicpm5 chat template's
        # default branch lets the model GENERATE <think> itself (verified
        # coherent on the stock stack); a fed think block (defined
        # enable_thinking) degrades this checkpoint to noise.
        return kwargs"""
c = src.count(old)
assert c == 1, (c,)
src = src.replace(old, new)
open(p, 'w').write(src)
print("P14 PATCHED")
PYEOF
python3 -c "import ast; ast.parse(open('$S').read()); print('SYNTAX_OK')" 2>/dev/null || \
  sudo -n docker exec c610-m3-boot python3 -c "import ast; ast.parse(open('/fx/refined/repo/InfiniLM/python/infinilm/server/inference_server.py').read()); print('SYNTAX_OK')"
echo P14_DONE