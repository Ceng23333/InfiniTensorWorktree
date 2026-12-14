#!/bin/bash
# Recipe A — serve GENERIC arm (TP4, cards 0-3) on C610.
# Quickstart Recipe A verbatim except: --device qy, C610 paths, image python3.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
# host-exclusive preflight: our names + operator-authorized tenant cleanup
sudo -n docker rm -f c610-recipeb-hf >/dev/null 2>&1 || true
sudo -n docker rm -f c610-16a3-tp1-small try2b-default-attn >/dev/null 2>&1 || true
pkill -9 -f inference_server.py 2>/dev/null || true
sleep 5
echo "=== dlsmi after preflight ==="
dlsmi 2>/dev/null | sed -n '10,18p'
if ss -ltn 2>/dev/null | grep -q ':8894 '; then echo "PORT 8894 BUSY"; exit 1; fi
sudo -n docker run -d --name c610-recipea-gg \
  --runtime dlrt --network host --shm-size 32g \
  -e DL_DEVICES=0,1,2,3 -e DENGLIN_DEVICES=0,1,2,3 \
  -e TZ=Asia/Shanghai -e HOME=/tmp/home \
  -e INFINITORCH_DEVICE_TYPE=qy \
  -e INFINILM_MARS_GEMM_BACKEND=infiniops \
  -e INFINILM_MARS_PAGED_CACHE_BACKEND=native \
  -e HCCL_SOCKET_IFNAME=eth0 \
  -e INFINILM_SHIM_BACKEND=1 \
  -e INFINITORCH_SHIM_ROOT=/fx/tree \
  -e INFINITORCH_M15_INSTANCE=vllm \
  -e INFINITORCH_M15_E2=0 \
  -e INFINITORCH_M15_TP_CAPTURE=1 \
  -e INFINITORCH_M15_TP_GENERIC=1 \
  -e PYTHONUNBUFFERED=1 \
  -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  -e LD_LIBRARY_PATH=/usr/local/dlgpu/sdk/lib:/r2b/infini-root/lib:/uni/InfiniLM/python/infinicore/lib:/fx/tree/InfiniLM/python/infinilm/lib:/usr/local/lib/python3.12/dist-packages/torch/lib \
  -e PYTHONPATH=/r2b/pydeps:/fx/tree:/fx/tree/vendored_vllm:/fx/tree/InfiniLM/python:/uni/InfiniLM/python \
  -v $FX:/fx:rw \
  -v /home/admin01/models:/models:ro \
  -v /home/admin01/workspace_c610/repro-minicpm5-16a3/infini-root:/r2b/infini-root:ro \
  -v /home/admin01/workspace_c610/repro-minicpm5-16a3/pydeps:/r2b/pydeps:ro \
  -v /home/admin01/workspace_c610/repro-minicpm5-16a3/InfiniTensorWorktree-unified-20261117:/uni:ro \
  --entrypoint /bin/bash \
  dl-vllm-minicpm5-16a3-qy:v2026.09.21 -lc 'source /usr/local/dlgpu/sdk/env.sh; export CUDA_HOME=/usr/local/dlgpu/sdk; exec python3 -u /fx/tree/InfiniLM/python/infinilm/server/inference_server.py --device qy --model /models/Qwen3-8B --tp 4 --model-backend shim --enable-paged-attn --cache-type paged --num-blocks 128 --block-size 256 --max-batch-size 1 --disable-prefix-caching --ignore-eos --host 127.0.0.1 --port 8894 > /fx/gg_serve_c610.log 2>&1'
echo LAUNCHED-recipeA
sudo -n docker ps --filter name=c610-recipea-gg --format '{{.Names}} | {{.Status}}'
