#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_oracle_serve.log
grep "STOCKDBG] L" $L | awk "!seen[\$0]++" | sed -n 1,58p
echo ===ANCHOR===
grep "ANCHOR" $L | tail -1
