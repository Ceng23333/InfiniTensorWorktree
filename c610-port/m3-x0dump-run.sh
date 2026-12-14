#!/bin/bash
set -e
sudo -n docker cp /tmp/r1/m3-hfdlg.py c610-m3-boot:/tmp/hfdlg.py
sudo -n docker cp /tmp/r1/m3-x0dump.py c610-m3-boot:/tmp/x0dump.py
sudo -n docker exec c610-m3-boot bash -c '
mkdir -p /tmp/hfst
cp /models/minicpm5.16a3.v0314-st/modeling_minicpm.py /models/minicpm5.16a3.v0314-st/configuration_minicpm.py /tmp/hfst/
python3 /tmp/hfdlg.py /tmp/hfst/modeling_minicpm.py
python3 /tmp/x0dump.py /tmp/hfst/modeling_minicpm.py
HFDBG=1 python3 /fx/m3_hfref_g.py 2>&1 | grep -e HFDBG -e "HFREF] logits" | head -10
'
echo X0DUMP-DONE