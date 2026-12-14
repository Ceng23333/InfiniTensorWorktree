#!/bin/bash
# M3DBG2 cycle: install instrumented vendored file, reboot shim, probe, grep.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
V=$FX/refined/repo/vendored_vllm/vllm_minicpm5_model_v3.py
cp $V $FX/vllm_minicpm5_model_v3.wip2-pre-dbg.py
cp /tmp/r1/vllm_minicpm5_model_v3.wip2.py $V
sudo -n docker exec c610-m3-boot python3 -c "import ast; ast.parse(open('/fx/refined/repo/vendored_vllm/vllm_minicpm5_model_v3.py').read()); print('SYNTAX_OK')"
bash /tmp/r1/m3-boot-dbg.sh
bash /tmp/r1/m3-dbgprobe.sh
echo "=== M3DBG2 traces ==="
grep -e M3DBG2 $FX/m3_boot.log | head -40
echo M3DBG2_CYCLE_DONE