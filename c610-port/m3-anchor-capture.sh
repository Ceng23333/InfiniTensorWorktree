#!/bin/bash
set -e
sudo -n docker start c610-m3-oracle >/dev/null 2>&1 || true
sleep 8
sudo -n docker cp /tmp/r1/m3-stock-patch.py c610-m3-oracle:/tmp/m3-stock-patch.py
sudo -n docker exec c610-m3-oracle python3 /tmp/m3-stock-patch.py
sudo -n docker restart c610-m3-oracle >/dev/null
for i in $(seq 1 40); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; break; fi
done
bash /tmp/r1/m3-oracle-anchor.sh >/dev/null 2>&1
FX=/home/admin01/workspace_c610/shim-freeze-20261214
grep -e "STOCKDBG] dl" -e "STOCKDBG] moeOUT" -e "STOCKDBG] logits" -e ANCHOR $FX/m3_oracle_serve.log | awk "!seen[\$0]++" | head -16
echo ANCHOR-CAPTURE-DONE