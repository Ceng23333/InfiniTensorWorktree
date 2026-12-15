#!/bin/bash
# Fresh container + ys vector check (per-expert y vs CPU).
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
bash $FX/m3-boot-dbg.sh
sudo -n docker cp /tmp/m3shd_r0.pt c610-m3-boot:/tmp/m3shd_r0.pt
sudo -n docker cp /tmp/m3shd_r1.pt c610-m3-boot:/tmp/m3shd_r1.pt
sudo -n docker cp $FX/m3-yscheck.py c610-m3-boot:/tmp/m3-yscheck.py
sudo -n docker exec c610-m3-boot ls -la /tmp/m3shd_r0.pt /tmp/m3-yscheck.py
echo ---YS-CHECK---
sudo -n docker exec c610-m3-boot bash -c "cd /tmp && timeout 900 python3 -u /tmp/m3-yscheck.py 2>&1 | tail -30"
echo M3FL10-DONE
