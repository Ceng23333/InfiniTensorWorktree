#!/bin/bash
sudo -n docker exec c610-m3-boot bash -c '
grep -n -B4 -A8 "_MLPDBG_N" /tmp/hfst/modeling_minicpm.py | head -30
'
