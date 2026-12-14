#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_boot.log
grep "M3DBG2] L" $L | awk "!seen[\$0]++" | head -12
echo ===DBGPROBE-OUT===
grep "DBG-OUT" /tmp/r1/cycle5.out
