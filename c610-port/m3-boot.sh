#!/bin/bash
# M3 boot: minicpm5-st through the refined shim, TP2, surface flag ON.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
sudo -n docker rm -f c610-m3-boot >/dev/null 2>&1 || true
sudo -n docker run -d --name c610-m3-boot \
  --runtime dlrt --network host --shm-size 32g \
  -e DL_DEVICES=0,1 -e DENGLIN_DEVICES=0,1 \
  -e TZ=Asia/Shanghai -e HOME=/tmp/home \
  -e INFINITORCH_DEVICE_TYPE=qy \
  -e INFINITORCH_SURFACE_MINICPM5_MOE=1 \
  -e INFINILM_MARS_GEMM_BACKEND=infiniops \
  -e INFINILM_MARS_PAGED_CACHE_BACKEND=native \
  -e HCCL_SOCKET_IFNAME=eth0 \
  -e INFINILM_SHIM_BACKEND=1 \
  -e INFINITORCH_SHIM_ROOT=/fx/refined/repo \
  -e INFINITORCH_M15_INSTANCE=vllm \
  -e INFINITORCH_M15_E2=0 \
  -e PYTHONUNBUFFERED=1 \
  -e LD_LIBRARY_PATH=/usr/local/dlgpu/sdk/lib:/r2b/infini-root/lib:/uni/InfiniLM/python/infinicore/lib:/fx/refined/repo/InfiniLM/python/infinilm/lib:/usr/local/lib/python3.12/dist-packages/torch/lib \
  -e PYTHONPATH=/r2b/pydeps:/fx/refined/repo/InfiniTorch:/fx/refined/repo:/fx/refined/repo/vendored_vllm:/fx/refined/repo/InfiniLM/python:/uni/InfiniLM/python \
  -v $FX:/fx:rw \
  -v /home/admin01/models:/models:ro \
  -v /home/admin01/workspace_c610/repro-minicpm5-16a3/infini-root:/r2b/infini-root:ro \
  -v /home/admin01/workspace_c610/repro-minicpm5-16a3/pydeps:/r2b/pydeps:ro \
  -v /home/admin01/workspace_c610/repro-minicpm5-16a3/InfiniTensorWorktree-unified-20261117:/uni:ro \
  --entrypoint /bin/bash \
  dl-vllm-minicpm5-16a3-qy:v2026.09.21 -lc "source /usr/local/dlgpu/sdk/env.sh; export CUDA_HOME=/usr/local/dlgpu/sdk; exec python3 -u /fx/refined/repo/InfiniLM/python/infinilm/server/inference_server.py --device qy --model /models/minicpm5.16a3.v0314-st --tp 2 --model-backend shim --enable-paged-attn --cache-type paged --num-blocks 128 --block-size 256 --max-batch-size 1 --disable-prefix-caching --ignore-eos --host 127.0.0.1 --port 8897 > /fx/m3_boot.log 2>&1"
echo LAUNCHED-m3
for i in $(seq 1 36); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:8897/health >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; break; fi
  if ! sudo -n docker ps --filter name=c610-m3-boot --format '{{.Names}}' 2>/dev/null | grep -q .; then echo "CONTAINER DIED after ~$((i*10))s"; break; fi
done
curl -sf -m 3 http://127.0.0.1:8897/health >/dev/null 2>&1 && echo HEALTH-OK || echo HEALTH-FAIL
echo "--- key lines ---"
grep -e "SHIM_TP_RANK_INIT" -e "ready" -e "Error" -e "error" -e "Traceback" -e "unmapped" -e "FAILED" -e "loader check" /fx/m3_boot.log | head -16
echo "--- tail ---"
tail -8 /fx/m3_boot.log
