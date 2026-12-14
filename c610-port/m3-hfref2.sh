#!/bin/bash
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
cp /tmp/r1/m3-hfref.py $FX/m3_hfref.py
sudo -n docker exec c610-m3-boot python3 /fx/m3_hfref.py 2>&1 | grep -v -e Warning -e FutureWarning -e "Config not found" -e "cache_position" -e check_model_inputs | tail -36
