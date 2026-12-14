#!/bin/bash
sudo -n docker exec c610-m3-boot bash -c '
sed -i "s|D + \"/modeling_minicpm.py\"|\"/tmp/hfst/modeling_minicpm.py\"|" /fx/m3_hfref_g.py
grep -n hfst /fx/m3_hfref_g.py | head -3
HFDBG=1 python3 /fx/m3_hfref_g.py 2>&1 | grep -e HFDBG -e "HFREF] logits" | head -6
'
