#!/bin/bash
sudo -n docker start c610-m3-boot >/dev/null 2>&1 || true
sleep 10
sudo -n docker exec c610-m3-boot bash -c '
HFDBG=1 python3 /fx/m3_hfref_g.py > /tmp/hfmlp.out 2>&1
grep -e MLPDBG -e HFDBG -e "HFREF] logits" /tmp/hfmlp.out | head -10
'
echo MLPDBG-DONE