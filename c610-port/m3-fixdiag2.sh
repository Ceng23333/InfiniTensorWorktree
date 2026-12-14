#!/bin/bash
ls -la /tmp/r1/m3-stock-fix.sh
head -5 /tmp/r1/m3-stock-fix.sh
sudo -n docker start c610-m3-oracle >/dev/null 2>&1
sleep 5
sudo -n docker exec c610-m3-oracle python3 - /opt/vllm_minicpm5/vllm_minicpm5/model.py <<'PYEOF'
print("EXEC-PY-OK")
import sys
print("argv:", sys.argv)
PYEOF
