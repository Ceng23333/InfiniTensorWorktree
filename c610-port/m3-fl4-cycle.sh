#!/bin/bash
# P21 verification cycle: shared-branch owned-snapshot fix, France probe first.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
R=$FX/refined/repo
TS=$(date +%H%M%S)
mkdir -p /tmp/m3fl4_backup_$TS
cp $R/vendored_vllm/vllm_minicpm5_model_v3.py /tmp/m3fl4_backup_$TS/
cp $FX/vllm_minicpm5_model_v3.live.py $R/vendored_vllm/vllm_minicpm5_model_v3.py
python3 -c "import ast; ast.parse(open('$R/vendored_vllm/vllm_minicpm5_model_v3.py').read()); print('SYNTAX-OK')"
bash $FX/m3-boot-dbg.sh
echo ---PROBE-FR---
bash $FX/m3-probe-fr.sh 2>&1 | grep -e COMPLETION
echo ---SHIM-DUMPS---
grep -e "L1 split" -e FULL0 -e FULL1 -e FULL2 -e FULL3 -e FULL8 -e "logits.0" -e "moe#0 topk" -e "loaded sh" -e "loaded e3" $FX/m3_boot.log | head -30
echo M3FL4-DONE
