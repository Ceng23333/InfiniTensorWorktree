#!/bin/bash
# Recipe A measured observe: leg_stream_probe against the TP4 GENERIC serve.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
mkdir -p $FX/artifacts/c610/recipeA_20261214
sudo -n docker exec -e LEG_PROBE_OUT=/fx/artifacts/c610/recipeA_20261214/leg_probe_gg_shim_tp4_c610.json \
  c610-recipea-gg bash -lc "source /usr/local/dlgpu/sdk/env.sh; cd /fx/tree && python3 tests/leg_stream_probe.py --port 8894 --model qwen3-8b --leg gg_shim_tp4_c610 --dataset /fx/evaldata/gsm8k200/default_test.jsonl --max-tokens 128 --limit 10 --warmup 1"
