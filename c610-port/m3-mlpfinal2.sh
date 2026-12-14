#!/bin/bash
sudo -n docker exec c610-m3-boot bash -c '
grep -c MLPDBG /tmp/hfst/modeling_minicpm.py
rm -rf /tmp/hfst/__pycache__
HFDBG=1 python3 /fx/m3_hfref_g.py > /tmp/hfmlp.out 2>&1
grep -e MLPDBG -e HFDBG -e "HFREF] logits" /tmp/hfmlp.out | head -10
'
echo MLPDBG-DONE