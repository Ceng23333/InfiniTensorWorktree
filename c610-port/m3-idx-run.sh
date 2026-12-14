#!/bin/bash
set -e
sudo -n docker cp /tmp/r1/m3-idxfix.py c610-m3-boot:/tmp/idxfix.py
sudo -n docker exec c610-m3-boot python3 /tmp/idxfix.py /tmp/hfst/modeling_minicpm.py
sudo -n docker exec c610-m3-boot bash -c '
HFDBG=1 python3 /fx/m3_hfref_g.py 2>&1 | grep -e HFDBG -e "HFREF] logits" | head -10
'
echo IDX-DONE