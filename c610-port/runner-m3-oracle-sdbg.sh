#!/bin/bash
# Relaunch the oracle with STOCKDBG=1.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
sudo -n docker rm -f c610-m3-oracle >/dev/null 2>&1 || true
sudo -n docker run -d --name c610-m3-oracle \
  --runtime dlrt --network host --shm-size 32g \
  -e DL_DEVICES=2,3 -e DENGLIN_DEVICES=2,3 \
  -e STOCKDBG=1 \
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
  --host 0.0.0.0 --port 18191 \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --max-model-len 16384 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --generation-config vllm > /fx/m3_oracle_serve.log 2>&1"
echo LAUNCHED-oracle-stockdbg
for i in $(seq 1 40); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; break; fi
  if ! sudo -n docker ps --filter name=c610-m3-oracle --format '{{.Names}}' 2>/dev/null | grep -q .; then echo "CONTAINER DIED"; tail -5 $FX/m3_oracle_serve.log; exit 1; fi
done
curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null 2>&1 && echo ORACLE-HEALTH-OK || echo ORACLE-HEALTH-FAIL
