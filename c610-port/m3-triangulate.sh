#!/bin/bash
L=/home/admin01/workspace_c610/shim-freeze-20261214/m3_boot.log
echo ===FF-OUT-L1===
grep "ff-attn] L1 OUT" $L | head -2
echo ===FF-OUT-L0===
grep "ff-attn] L0 OUT" $L | head -1
echo ===SHIM-RES===
grep "M3DBG2] L" $L | awk "!seen[\$0]++" | head -8
echo ===RIG-BOS-L1===
sudo -n docker exec c610-m3-boot python3 /fx/m3_cpuref_bos.py 2>/dev/null | grep -e "L1 res" -e "L0 res" | head -2
