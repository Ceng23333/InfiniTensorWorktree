#!/bin/bash
# M3SHD cycle: dump shim shared/e3 weights + branch vectors, crosscheck vs ckpt.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
R=$FX/refined/repo
TS=$(date +%H%M%S)
mkdir -p /tmp/m3fl5_backup_$TS
cp $R/vendored_vllm/vllm_minicpm5_model_v3.py /tmp/m3fl5_backup_$TS/
cp $FX/vllm_minicpm5_model_v3.live.py $R/vendored_vllm/vllm_minicpm5_model_v3.py
python3 -c "import ast; ast.parse(open('$R/vendored_vllm/vllm_minicpm5_model_v3.py').read()); print('SYNTAX-OK')"
bash $FX/m3-boot-dbg.sh
echo ---PROBE-FR---
bash $FX/m3-probe-fr.sh 2>&1 | grep -e COMPLETION
echo ---DUMPS---
grep -e "L1 split" -e M3SHD -e FULL1 -e "loaded sh" $FX/m3_boot.log | head -12
echo ---FETCH---
sudo -n docker cp c610-m3-boot:/tmp/m3shd_r0.pt /tmp/m3shd_r0.pt
sudo -n docker cp c610-m3-boot:/tmp/m3shd_r1.pt /tmp/m3shd_r1.pt
ls -la /tmp/m3shd_r*.pt
sudo -n docker cp $FX/m3-shdcheck.py c610-m3-boot:/tmp/m3-shdcheck.py
sudo -n docker cp /tmp/m3shd_r0.pt c610-m3-boot:/tmp/m3shd_r0.pt
sudo -n docker cp /tmp/m3shd_r1.pt c610-m3-boot:/tmp/m3shd_r1.pt
echo ---CHECK---
sudo -n docker exec c610-m3-boot bash -c "cd /tmp && timeout 600 python3 -u /tmp/m3-shdcheck.py 2>&1 | tail -25"
echo M3FL5-DONE
