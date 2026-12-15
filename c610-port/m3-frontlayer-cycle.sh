#!/bin/bash
# M3 front-layer discriminator cycle: L0/L1 MLP + attention fingerprints, HF vs shim.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
R=$FX/refined/repo
TS=$(date +%H%M%S)
mkdir -p /tmp/m3fl_backup_$TS
cp $R/vendored_vllm/vllm_minicpm5_model_v3.py /tmp/m3fl_backup_$TS/
cp $R/vendored_vllm/vllm_compat_il.py /tmp/m3fl_backup_$TS/
cp $FX/vllm_minicpm5_model_v3.live.py $R/vendored_vllm/vllm_minicpm5_model_v3.py
cp $FX/vllm_compat_il.live.py $R/vendored_vllm/vllm_compat_il.py
python3 -c "import ast; ast.parse(open('$R/vendored_vllm/vllm_minicpm5_model_v3.py').read()); ast.parse(open('$R/vendored_vllm/vllm_compat_il.py').read()); print('SYNTAX-OK')"
bash $FX/m3-boot-dbg.sh
echo ---PROBE---
bash $FX/m3-coherence.sh > /tmp/m3fl_probe.txt 2>&1 || true
grep -e "COMPLETION" /tmp/m3fl_probe.txt | head -2
echo ---SHIM-DUMPS---
grep -e "dlayer model.layers.0" -e "dlayer model.layers.1" -e "q2tp" \
     -e "FULL0" -e "FULL1" -e "FULL2" -e "FULL3" \
     -e "L1 split" -e "logits.0" $FX/m3_boot.log | head -80
echo ---HF-RUNNER---
sudo -n docker exec c610-m3-boot bash -lc "source /usr/local/dlgpu/sdk/env.sh; cd /fx && timeout 1200 python3 -u /fx/m3-hfmlp.py" 2>&1 | tail -60
echo M3FRONTLAYER-CYCLE-DONE
