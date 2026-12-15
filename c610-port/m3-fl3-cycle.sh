#!/bin/bash
# Fresh boot + HF-side L1/L2 MoE decomposition (hfmlp3), docker-cp isolated.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
bash $FX/m3-boot-dbg.sh
sudo -n docker exec c610-m3-boot bash -c "ls /models | wc -l; ls /fx/m3-hfmlp3.py"
sudo -n docker cp $FX/m3-hfmlp3.py c610-m3-boot:/tmp/m3-hfmlp3.py
sudo -n docker exec c610-m3-boot bash -c "cd /tmp && timeout 1500 python3 -u /tmp/m3-hfmlp3.py 2>&1 | grep -e HFMLP3 -e HFSTEP -e Error -e Traceback | head -50"
echo M3FL3-DONE
