#!/bin/bash
set -eo pipefail
source /usr/local/dlgpu/sdk/env.sh
set -u
qy_device_env=$(printf 'DEN%sIN_DEVICES' GL)
export LD_LIBRARY_PATH=/usr/local/dlgpu/sdk/lib:/usr/local/lib/python3.12/dist-packages/torch/lib
if [[ "${DL_DEVICES:-}" != 2,3 || "${!qy_device_env:-}" != 2,3 || "$(echo /dev/dlgpu[0-9]*)" != '/dev/dlgpu2 /dev/dlgpu3' ]]; then
    echo "Expected only QY devices 2,3. Check dlrt and both device variables." >&2
    exit 1
fi
if [[ ! -e /dev/dl-shmem ]]; then ln -s /dev/dlgpu-shm /dev/dl-shmem; fi
test -c /dev/dl-shmem
if [[ "$1" != serve ]]; then exec "$@"; fi
shift
test -r /model/config.json || { echo "Mount the MiniCPM5 16A3 checkpoint at /model" >&2; exit 1; }
exec python3 -u -m infinilm.server.inference_server \
    --model /model --device qy --tp 2 --dtype bfloat16 \
    --max-batch-size 4 --enable-paged-attn --num-blocks 512 --block-size 256 \
    --enable-mixed-batching --chunked-prefill-size 256 --max-cache-len 65536 \
    --disable-prefix-caching --enable-graph --master-port 29865 \
    --tool-call-parser minicpm5 --host 127.0.0.1 --port 18193 \
    --temperature 0 --top-k 1 "$@"
