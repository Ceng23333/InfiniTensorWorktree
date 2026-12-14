#!/bin/bash
# Recipe B teardown + artifact archive (after the probe completes).
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
mkdir -p $FX/artifacts/c610/recipeB_20261214
# probe JSON (lands first per quickstart) + server log + env/dlsmi snapshots
sudo -n docker exec c610-recipeb-hf cat /tmp/leg_probe_gb_shim_hf_c610.json > $FX/artifacts/c610/recipeB_20261214/leg_probe_gb_shim_hf_c610.json 2>/dev/null || echo "probe json not found (check probe output)"
cp $FX/gb_serve_c610.log $FX/artifacts/c610/recipeB_20261214/
sudo -n docker exec c610-recipeb-hf env | sort > $FX/artifacts/c610/recipeB_20261214/container-env.txt 2>/dev/null || true
dlsmi 2>/dev/null > $FX/artifacts/c610/recipeB_20261214/dlsmi-at-teardown.txt
# teardown — our container only
sudo -n docker rm -f c610-recipeb-hf >/dev/null
sleep 3
dlsmi 2>/dev/null | sed -n '10,20p' > $FX/artifacts/c610/recipeB_20261214/dlsmi-after-teardown.txt
cat $FX/artifacts/c610/recipeB_20261214/dlsmi-after-teardown.txt
echo "=== archived ==="
ls -la $FX/artifacts/c610/recipeB_20261214/
md5sum $FX/artifacts/c610/recipeB_20261214/leg_probe_gb_shim_hf_c610.json 2>/dev/null || true
echo TEARDOWN_DONE
