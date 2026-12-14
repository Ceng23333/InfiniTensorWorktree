#!/bin/bash
curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null && echo ORACLE-UP || echo ORACLE-DOWN
sudo -n docker exec c610-m3-oracle grep -c "STOCKDBG" /opt/vllm_minicpm5/vllm_minicpm5/model.py 2>&1 | tail -1
sudo -n docker exec c610-m3-oracle grep -c "_dlc" /opt/vllm_minicpm5/vllm_minicpm5/model.py 2>&1 | tail -1
bash /tmp/r1/m3-oracle-anchor.sh 2>&1 | grep -e STATUS -e TEXT | head -2
FX=/home/admin01/workspace_c610/shim-freeze-20261214
grep -e "STOCKDBG] dl" -e "STOCKDBG] moeOUT" -e ANCHOR $FX/m3_oracle_serve.log | awk "!seen[\$0]++" | head -14
