#!/bin/bash
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
sudo -n docker rm -f c610-m3-oracle >/dev/null 2>&1 || true
bash /tmp/r1/runner-m3-oracle-sdbg.sh > /tmp/r1/bootS2.out 2>&1
grep -e READY -e HEALTH /tmp/r1/bootS2.out | head -2
# re-apply the residual-only STOCKDBG patch (fresh container = unpatched)
bash /tmp/r1/patch-stockdbg.sh
sudo -n docker restart c610-m3-oracle >/dev/null
for i in $(seq 1 40); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; break; fi
done
bash /tmp/r1/m3-oracle-anchor.sh >/dev/null 2>&1
FX2=$FX
grep -e "STOCKDBG] L" $FX2/m3_oracle_serve.log | awk "!seen[\$0]++" | head -30
echo ORACLE-TRACE-DONE