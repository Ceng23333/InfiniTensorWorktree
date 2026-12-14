#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_boot.log
echo ===PREFILLS===
grep "emb shape" $L | grep -v "shape=(1," | tail -4
echo ===LAST-PREFILL-IDS===
grep "ids\[" $L | grep 130072 | tail -1 | head -c 800
echo
