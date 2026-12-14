#!/bin/bash
# Recipe B — HF-bound instance (TP1 thread mode, graphs-off, B=1) on C610 GPU 2.
# Quickstart Recipe B verbatim except: --device qy, C610 paths, GPU pin 2.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
# preflight: scoped to OUR names only; tenants on GPUs 0/1 untouched
sudo -n docker rm -f c610-recipeb-hf >/dev/null 2>&1 || true
if ss -ltn 2>/dev/null | grep -q ':8895 '; then echo "PORT 8895 BUSY"; exit 1; fi
sudo -n docker run -d --name c610-recipeb-hf \
  --runtime dlrt --network host --shm-size 16g \
  -e DL_DEVICES=2 -e DENGLIN_DEVICES=2 \
  -e TZ=Asia/Shanghai -e HOME=/tmp/home \
  -e INFINITORCH_DEVICE_TYPE=qy \
  -e INFINILM_MARS_GEMM_BACKEND=infiniops \
  -e INFINILM_MARS_PAGED_CACHE_BACKEND=native \
  -e HCCL_SOCKET_IFNAME=eth0 \
  -e INFINILM_SHIM_BACKEND=1 \
  -e INFINITORCH_SHIM_ROOT=/fx/tree \
  -e INFINITORCH_M15_INSTANCE=hf \
  -e INFINITORCH_M15_HF_MODELING=/usr/local/lib/python3.12/dist-packages/transformers/models/qwen3/modeling_qwen3.py \
  -e INFINITORCH_M15_E2=0 \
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
  dl-vllm-minicpm5-16a3-qy:v2026.09.21 -lc 'source /usr/local/dlgpu/sdk/env.sh; export CUDA_HOME=/usr/local/dlgpu/sdk; exec python3 -u /fx/tree/InfiniLM/python/infinilm/server/inference_server.py --device qy --model /models/Qwen3-8B --model-backend shim --enable-paged-attn --cache-type paged --num-blocks 128 --block-size 256 --max-batch-size 1 --disable-prefix-caching --ignore-eos --host 127.0.0.1 --port 8895 > /fx/gb_serve_c610.log 2>&1'
echo LAUNCHED
sudo -n docker ps --filter name=c610-recipeb-hf --format '{{.Names}} | {{.Status}}'
