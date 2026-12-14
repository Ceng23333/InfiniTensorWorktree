#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_boot.log
echo ===SHIM-VECTOR-DUMPS===
grep -e "x0=" -e "h0=" -e "r0=" -e "a0=" $L | head -8
echo ===SHIM-GATES===
grep "gatesig" $L | awk "!seen[\$0]++" | head -4
