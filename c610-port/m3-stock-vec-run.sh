#!/bin/bash
set -e
curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null && echo ORACLE-UP || { sudo -n docker start c610-m3-oracle >/dev/null; sleep 10; }
sudo -n docker cp /tmp/r1/m3-stock-vec.py c610-m3-oracle:/tmp/m3-stock-vec.py
sudo -n docker exec c610-m3-oracle python3 /tmp/m3-stock-vec.py
sudo -n docker restart c610-m3-oracle >/dev/null
for i in $(seq 1 40); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; break; fi
done
bash /tmp/r1/m3-oracle-anchor.sh 2>&1 | grep -e STATUS -e TEXT
FX=/home/admin01/workspace_c610/shim-freeze-20261214
grep -e "dl0 attn" -e "dl1 attn" -e "dl2 attn" $FX/m3_oracle_serve.log | awk "!seen[\$0]++" | head -6
echo STOCK-VEC-DONE