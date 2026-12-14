#!/bin/bash
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
sudo -n docker exec -e LEG_PROBE_OUT=/fx/artifacts/c610/minicpm5/m3_probe_short.json \
  c610-m3-boot bash -lc "source /usr/local/dlgpu/sdk/env.sh; cd /fx/refined/repo && timeout 300 python3 tests/leg_stream_probe.py --port 8897 --model minicpm5.16a3.v0314-st --leg minicpm5_tp2_shim_short --dataset /fx/evaldata/gsm8k200/default_test.jsonl --max-tokens 16 --limit 2 --warmup 1"
echo PROBE_SHORT_DONE
