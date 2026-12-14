#!/bin/bash
# M2: live boot decline — run the refined shim serve on minicpm5-st and
# capture the SERVE_SURFACE_DECLINE (fail-closed, pre-device).
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
R=$FX/refined/repo
sudo -n docker rm -f c610-m2-boot >/dev/null 2>&1 || true
sudo -n docker run -d --name c610-m2-boot \
  --runtime dlrt --network host --shm-size 16g \
  -e DL_DEVICES=0 -e DENGLIN_DEVICES=0 \
  -e TZ=Asia/Shanghai -e HOME=/tmp/home \
  -e INFINITORCH_DEVICE_TYPE=qy \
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
  dl-vllm-minicpm5-16a3-qy:v2026.09.21 -lc "source /usr/local/dlgpu/sdk/env.sh; export CUDA_HOME=/usr/local/dlgpu/sdk; exec python3 -u /fx/refined/repo/InfiniLM/python/infinilm/server/inference_server.py --device qy --model /models/minicpm5.16a3.v0314-st --tp 2 --model-backend shim --enable-paged-attn --cache-type paged --num-blocks 128 --block-size 256 --max-batch-size 1 --disable-prefix-caching --ignore-eos --host 127.0.0.1 --port 8897 > /fx/m2_boot.log 2>&1"
sleep 45
echo "=== container state ==="
sudo -n docker ps -a --filter name=c610-m2-boot --format '{{.Names}} | {{.Status}}'
echo "=== boot log: decline + ledger ==="
grep -e "SERVE_SURFACE_DECLINE" -e "moe\." -e "ShimNotImplemented" -e "ledger" $FX/m2_boot.log | head -12
echo "=== any GPU touched? (dlsmi should be baseline) ==="
dlsmi 2>/dev/null | sed -n '12,19p'
sudo -n docker rm -f c610-m2-boot >/dev/null 2>&1 || true
cp $FX/m2_boot.log $FX/artifacts/c610/minicpm5/m2_boot.log
echo M2_BOOT_DECLINE_DONE
