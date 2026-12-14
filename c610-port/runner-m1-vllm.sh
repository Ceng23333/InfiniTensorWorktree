#!/bin/bash
# M1 step 2: native vLLM leg on qy — dl-vllm image, Nov-harness flags, -st checkpoint.
# TP4 is BLOCKED by a stock-image bug: /opt/vllm_minicpm5/vllm_minicpm5/model.py
# mishandles gated-attention qkv split when kv heads (2) < TP ranks (4) —
# k view(-1, 1, 128) fails on 192 elems during dummy run (2026-12-14, m1_vllm_serve.log).
# Baseline runs TP2 (kvh=2 -> 1/rank, integral); shim leg targets TP2 for a
# same-TP pair. Arg: TP (default 2).
set -e
TP=${1:-2}
FX=/home/admin01/workspace_c610/shim-freeze-20261214
test -f /home/admin01/models/minicpm5.16a3.v0314-st/model.safetensors.index.json || { echo "NO -st INDEX — run reshard first"; exit 1; }
sudo -n docker rm -f c610-m1-vllm >/dev/null 2>&1 || true
if ss -ltn 2>/dev/null | grep -q ':18190 '; then echo "PORT 18190 BUSY"; exit 1; fi
DEVS=$(seq -s, 0 $((TP-1)))
sudo -n docker run -d --name c610-m1-vllm \
  --runtime dlrt --network host --shm-size 32g \
  -e DL_DEVICES=$DEVS -e DENGLIN_DEVICES=$DEVS \
  -e TZ=Asia/Shanghai -e HOME=/tmp/home \
  -v $FX:/fx:rw \
  -v /home/admin01/models:/models:ro \
  --entrypoint /bin/bash \
  dl-vllm-minicpm5-16a3-qy:v2026.09.21 -lc "
set -euo pipefail
if [[ -e /dev/denglin-shm ]]; then ln -sfn /dev/denglin-shm /dev/dl-shmem
elif [[ -e /dev/dlgpu-shm && ! -e /dev/dl-shmem ]]; then ln -sfn /dev/dlgpu-shm /dev/dl-shmem; fi
set +u; source /usr/local/dlgpu/sdk/env.sh; set -u
export CUDA_HOME=/usr/local/dlgpu/sdk
exec python3 -m vllm.entrypoints.openai.api_server \
  --model /models/minicpm5.16a3.v0314-st \
  --served-model-name MiniCPM5-16A3 \
  --host 0.0.0.0 --port 18190 \
  --dtype bfloat16 \
  --tensor-parallel-size $TP \
  --max-model-len 16384 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --generation-config vllm > /fx/m1_vllm_serve.log 2>&1"
echo LAUNCHED-m1-vllm-TP$TP
sudo -n docker ps --filter name=c610-m1-vllm --format '{{.Names}} | {{.Status}}'
