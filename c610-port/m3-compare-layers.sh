#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_boot.log
echo ===SHIM-PREFILL-IDS===
grep "ids\[" $L | head -1 | head -c 400
echo
echo ===SHIM-LAYERS===
grep "] L" $L | awk "!seen[\$0]++" | head -30
echo ===CPUREF15-LAYERS===
grep "] L" /home/admin01/workspace_c610/shim-freeze-20261214/m3_cpuref15_output.txt 2>/dev/null | head -30
echo ===CPUREF15-FULL===
sudo -n docker exec c610-m3-boot python3 /fx/m3_cpuref15.py 2>/dev/null | grep "] L" | head -30
