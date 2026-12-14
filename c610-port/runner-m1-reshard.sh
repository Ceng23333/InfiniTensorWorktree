#!/bin/bash
# M1 step 1: reshard the single-file checkpoint to sharded safetensors (CPU-only container).
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
sudo -n docker run --rm --name c610-m1-reshard \
  -v $FX:/fx:rw \
  -v /home/admin01/models:/models:rw \
  -e HOME=/tmp/home -e TZ=Asia/Shanghai \
  --entrypoint /bin/bash \
  dl-vllm-minicpm5-16a3-qy:v2026.09.21 -lc "python3 /fx/m1-reshard.py"
