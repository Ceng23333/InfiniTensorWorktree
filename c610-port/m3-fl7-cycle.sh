#!/bin/bash
# Fresh container + run shdcheck3 (e3 partials vs shim dumps) early in life.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
bash $FX/m3-boot-dbg.sh
sudo -n docker exec c610-m3-boot bash -c "ls /models | wc -l"
sudo -n docker cp /tmp/m3shd_r0.pt c610-m3-boot:/tmp/m3shd_r0.pt
sudo -n docker cp /tmp/m3shd_r1.pt c610-m3-boot:/tmp/m3shd_r1.pt
sudo -n docker cp $FX/m3-shdcheck3.py c610-m3-boot:/tmp/m3-shdcheck3.py
sudo -n docker exec c610-m3-boot ls -la /tmp/m3shd_r0.pt /tmp/m3-shdcheck3.py
echo ---CHECK3---
sudo -n docker exec c610-m3-boot bash -c "cd /tmp && timeout 600 python3 -u /tmp/m3-shdcheck3.py 2>&1 | tail -14"
echo M3FL7-DONE
