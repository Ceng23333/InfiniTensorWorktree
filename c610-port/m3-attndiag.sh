#!/bin/bash
curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null && echo ORACLE-UP || echo ORACLE-DOWN
sudo -n docker exec c610-m3-oracle grep -c ATTNDBG /opt/vllm_minicpm5/vllm_minicpm5/model.py 2>&1 | tail -1
bash /tmp/r1/m3-oracle-anchor.sh 2>&1 | grep -e STATUS -e TEXT
FX=/home/admin01/workspace_c610/shim-freeze-20261214
grep -e ATTNDBG -e "ANCHOR] chat" $FX/m3_oracle_serve.log | tail -8
