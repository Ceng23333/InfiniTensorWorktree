#!/bin/bash
curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null && echo ORACLE-UP || echo ORACLE-DOWN
bash /tmp/r1/m3-oracle-anchor.sh
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_oracle_serve.log
grep -e STOCKDBG -e ANCHOR $L | awk "!seen[\$0]++" | head -34
