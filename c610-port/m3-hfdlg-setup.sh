#!/bin/bash
set -e
sudo -n docker exec c610-m3-boot bash -c '
mkdir -p /tmp/hfst
cp /models/minicpm5.16a3.v0314-st/modeling_minicpm.py /models/minicpm5.16a3.v0314-st/configuration_minicpm.py /tmp/hfst/
'
sudo -n docker cp /tmp/r1/m3-hfdlg.py c610-m3-boot:/tmp/hfdlg.py
sudo -n docker exec c610-m3-boot python3 /tmp/hfdlg.py /tmp/hfst/modeling_minicpm.py
echo HFDBG-SETUP-DONE