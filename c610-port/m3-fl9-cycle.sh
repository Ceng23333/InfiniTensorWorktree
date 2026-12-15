#!/bin/bash
# Full L1 expert-AR audit: boot, probe, extract ARDBG L1 slice, compare vs CPU.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
L=$FX/m3_boot.log
bash $FX/m3-boot-dbg.sh
echo ---PROBE-FR---
bash $FX/m3-probe-fr.sh 2>&1 | grep -e COMPLETION
A=$(grep -n "M3SHD] e3 r0" $L | head -1 | cut -d: -f1)
B=$(grep -n "L1 split" $L | head -1 | cut -d: -f1)
echo "slice: $A..$B"
sed -n "${A},${B}p" $L | grep "ARDBG" > /tmp/m3ardbg.txt
wc -l /tmp/m3ardbg.txt
sudo -n docker cp /tmp/m3ardbg.txt c610-m3-boot:/tmp/m3ardbg.txt
sudo -n docker cp /tmp/m3shd_r0.pt c610-m3-boot:/tmp/m3shd_r0.pt
sudo -n docker cp /tmp/m3shd_r1.pt c610-m3-boot:/tmp/m3shd_r1.pt
sudo -n docker cp $FX/m3-ardcheck.py c610-m3-boot:/tmp/m3-ardcheck.py
echo ---ARD-CHECK---
sudo -n docker exec c610-m3-boot bash -c "cd /tmp && timeout 900 python3 -u /tmp/m3-ardcheck.py 2>&1 | tail -20"
echo M3FL9-DONE
