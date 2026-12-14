#!/bin/bash
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
cp /tmp/r1/m3-ckpt-embed.py $FX/m3_ckpt_embed.py
sudo -n docker exec c610-m3-boot python3 /fx/m3_ckpt_embed.py 2>/dev/null
