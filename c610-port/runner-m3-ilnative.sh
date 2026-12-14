#!/bin/bash
# Native InfiniLM TP2 reference — SAME refined tree + server binary as the shim
# (no --model-backend shim, no shim env), cards 2/3, port 18043.
# Apples-to-apples oracle: server/template identical, only the backend differs.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
sudo -n docker rm -f c610-m3-ilnat >/dev/null 2>&1 || true
if ss -ltn 2>/dev/null | grep -q ':18043 '; then echo "PORT 18043 BUSY"; exit 1; fi
sudo -n docker run -d --name c610-m3-ilnat \
  --runtime dlrt --network host --shm-size 32g \
  -e DL_DEVICES=2,3 -e DENGLIN_DEVICES=2,3 \
  -e TZ=Asia/Shanghai -e HOME=/tmp/home \
  -e INFINITORCH_DEVICE_TYPE=qy \
  -e INFINILM_MARS_GEMM_BACKEND=infiniops \
  -e INFINILM_MARS_PAGED_CACHE_BACKEND=native \
  -e HCCL_SOCKET_IFNAME=eno3 -e INFINICCL_SOCKET_IFNAME=eno3 \
  -e PYTHONUNBUFFERED=1 \
  -e LD_LIBRARY_PATH=/usr/local/dlgpu/sdk/lib:/r2b/infini-root/lib:/uni/InfiniLM/python/infinicore/lib:/fx/refined/repo/InfiniLM/python/infinilm/lib:/usr/local/lib/python3.12/dist-packages/torch/lib \
  -e PYTHONPATH=/r2b/pydeps:/fx/refined/repo/InfiniTorch:/fx/refined/repo:/fx/refined/repo/InfiniLM/python:/uni/InfiniLM/python \
  -v $FX:/fx:rw \
  -v /home/admin01/models:/models:ro \
  -v /home/admin01/workspace_c610/repro-minicpm5-16a3/infini-root:/r2b/infini-root:ro \
  -v /home/admin01/workspace_c610/repro-minicpm5-16a3/pydeps:/r2b/pydeps:ro \
  -v /home/admin01/workspace_c610/repro-minicpm5-16a3/InfiniTensorWorktree-unified-20261117:/uni:ro \
  --entrypoint /bin/bash \
  dl-vllm-minicpm5-16a3-qy:v2026.09.21 -lc "source /usr/local/dlgpu/sdk/env.sh; export CUDA_HOME=/usr/local/dlgpu/sdk; exec python3 -u /fx/refined/repo/InfiniLM/python/infinilm/server/inference_server.py --device qy --model /models/minicpm5.16a3.v0314-st --tp 2 --enable-paged-attn --cache-type paged --num-blocks 128 --block-size 256 --max-batch-size 1 --disable-prefix-caching --ignore-eos --host 127.0.0.1 --port 18043 > /fx/m3_ilnat_boot.log 2>&1"
echo LAUNCHED-ilnat
for i in $(seq 1 40); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:18043/health >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; break; fi
  if ! sudo -n docker ps --filter name=c610-m3-ilnat --format '{{.Names}}' 2>/dev/null | grep -q .; then echo "CONTAINER DIED after ~$((i*10))s"; tail -6 $FX/m3_ilnat_boot.log; exit 1; fi
done
curl -sf -m 3 http://127.0.0.1:18043/health >/dev/null 2>&1 && echo ILNAT-HEALTH-OK || echo ILNAT-HEALTH-FAIL
