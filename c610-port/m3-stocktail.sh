#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_oracle_serve.log
grep -e "STOCKDBG] L" -e "STOCKDBG] logits" $L | awk "!seen[\$0]++" | sed -n 25,60p
echo ===TEXT===
grep "TEXT:" /tmp/r1/stockgrab.out 2>/dev/null | head -1
grep "TEXT:" /home/admin01/workspace_c610/shim-freeze-20261214/m3_oracle_serve.log 2>/dev/null | tail -1
