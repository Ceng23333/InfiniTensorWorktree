#!/bin/bash
# Recipe A teardown + artifact archive.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
A=$FX/artifacts/c610/recipeA_20261214
mkdir -p $A
cp $FX/gg_serve_c610.log $A/
sudo -n docker exec c610-recipea-gg env | sort > $A/container-env.txt 2>/dev/null || true
dlsmi 2>/dev/null > $A/dlsmi-at-teardown.txt
echo "=== G-C probes (all positions) ==="
grep -e "G-C probe" $FX/gg_serve_c610.log | sort | uniq -c | sort -rn | head -8
echo "=== decode step count ==="
grep -c "step p=" $FX/gg_serve_c610.log || true
sudo -n docker rm -f c610-recipea-gg >/dev/null
sleep 3
dlsmi 2>/dev/null | sed -n '10,20p' > $A/dlsmi-after-teardown.txt
cat $A/dlsmi-after-teardown.txt
echo "=== archived ==="
ls -la $A/
echo "=== probe json ==="
cat $A/leg_probe_gg_shim_tp4_c610.json 2>/dev/null | head -20
echo TEARDOWN_A_DONE
