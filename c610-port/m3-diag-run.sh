#!/bin/bash
set -e
sudo -n docker cp /tmp/r1/m3-diagpatch.py c610-m3-boot:/tmp/dp.py
sudo -n docker exec c610-m3-boot python3 /tmp/dp.py /tmp/hfst/modeling_minicpm.py
sudo -n docker restart c610-m3-boot >/dev/null
for i in $(seq 1 30); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:8897/health >/dev/null 2>&1; then echo "SHIM READY"; break; fi
done
sudo -n docker exec c610-m3-boot bash -c '
HFDBG=1 python3 /fx/m3_hfref_g.py 2>&1 | grep -e HFDBG -e PATCHED -e "HFREF] logits" | head -12
'
echo DIAG-DONE