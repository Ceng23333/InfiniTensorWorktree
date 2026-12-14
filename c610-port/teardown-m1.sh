#!/bin/bash
# M1 teardown + artifact archive.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
A=$FX/artifacts/c610/minicpm5/m1
mkdir -p $A
sudo -n docker logs --tail 200 c610-m1-vllm > $A/vllm-logs-tail.txt 2>&1 || true
cp $FX/m1_vllm_serve.log $A/ 2>/dev/null || true
cp $FX/m1_reshard_manifest.json $A/ 2>/dev/null || true
dlsmi 2>/dev/null > $A/dlsmi-at-teardown.txt
sudo -n docker rm -f c610-m1-vllm >/dev/null 2>&1 || true
sleep 3
dlsmi 2>/dev/null | sed -n '10,20p' > $A/dlsmi-after-teardown.txt
cat $A/dlsmi-after-teardown.txt
echo "=== archived ==="
ls -la $A/
echo M1_TEARDOWN_DONE
