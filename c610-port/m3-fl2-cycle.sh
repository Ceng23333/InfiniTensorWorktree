#!/bin/bash
# Front-layer discriminator cycle 2: ANCHORED France-prompt input, both engines.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
R=$FX/refined/repo
TS=$(date +%H%M%S)
mkdir -p /tmp/m3fl2_backup_$TS
cp $R/vendored_vllm/vllm_minicpm5_model_v3.py /tmp/m3fl2_backup_$TS/
cp $R/vendored_vllm/vllm_compat_il.py /tmp/m3fl2_backup_$TS/
cp $FX/vllm_minicpm5_model_v3.live.py $R/vendored_vllm/vllm_minicpm5_model_v3.py
cp $FX/vllm_compat_il.live.py $R/vendored_vllm/vllm_compat_il.py
python3 -c "import ast; ast.parse(open('$R/vendored_vllm/vllm_minicpm5_model_v3.py').read()); ast.parse(open('$R/vendored_vllm/vllm_compat_il.py').read()); print('SYNTAX-OK')"
bash $FX/m3-boot-dbg.sh
sudo -n docker exec c610-m3-boot ls /fx/m3-hfstep.py /fx/m3-hfmlp2.py
echo ---PROBE-FR---
bash $FX/m3-probe-fr.sh 2>&1 | grep -e COMPLETION
echo ---SHIM-DUMPS---
grep -e MLPIN -e "q2tp" -e "L1 split" -e dlayer -e FULL0 -e FULL1 -e FULL2 -e FULL3 -e "logits.0" $FX/m3_boot.log | head -60
echo ---HFSTEP-ANCHOR---
sudo -n docker exec c610-m3-boot bash -c "cd /fx && timeout 1500 python3 -u /fx/m3-hfstep.py 2>&1 | tail -36"
echo ---HFMLP2---
sudo -n docker exec c610-m3-boot bash -c "cd /fx && timeout 1500 python3 -u /fx/m3-hfmlp2.py 2>&1 | tail -40"
echo M3FL2-CYCLE-DONE
