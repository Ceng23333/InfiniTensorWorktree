#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_oracle_serve.log
echo ===LOG-TAIL===
tail -5 $L
echo ===PROBE===
bash /tmp/r1/m3-oracle-anchor.sh
echo ===POST-PROBE-GREP===
grep -e STOCKDBG -e ANCHOR $L | tail -34
