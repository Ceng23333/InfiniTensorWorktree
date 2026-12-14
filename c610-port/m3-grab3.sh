#!/bin/bash
curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null && echo UP || echo DOWN
echo ===PROBE===
bash /tmp/r1/m3-oracle-anchor.sh 2>&1 | grep -e STATUS -e TEXT
echo ===LOG===
FX=/home/admin01/workspace_c610/shim-freeze-20261214
grep -e ATTNDBG -e "ANCHOR] chat" -e "STOCKDBG] logits" $FX/m3_oracle_serve.log | awk "!seen[\$0]++" | head -8
