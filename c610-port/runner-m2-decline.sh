#!/bin/bash
# M2: run the minicpm5 decline classification (CPU-only) on the refined stack.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
mkdir -p $FX/artifacts/c610/minicpm5
sudo -n docker run --rm --name c610-m2-decline \
  -v $FX:/fx:rw \
  -v /home/admin01/models:/models:ro \
  -v /home/admin01/workspace_c610/repro-minicpm5-16a3/infini-root:/r2b/infini-root:ro \
  -v /home/admin01/workspace_c610/repro-minicpm5-16a3/pydeps:/r2b/pydeps:ro \
  -v /home/admin01/workspace_c610/repro-minicpm5-16a3/InfiniTensorWorktree-unified-20261117:/uni:ro \
  -e LD_LIBRARY_PATH=/usr/local/dlgpu/sdk/lib:/r2b/infini-root/lib:/uni/InfiniLM/python/infinicore/lib:/fx/refined/repo/InfiniLM/python/infinilm/lib:/usr/local/lib/python3.12/dist-packages/torch/lib \
  -e HOME=/tmp/home -e TZ=Asia/Shanghai \
  --entrypoint /bin/bash \
  dl-vllm-minicpm5-16a3-qy:v2026.09.21 -lc "source /usr/local/dlgpu/sdk/env.sh; exec python3 /fx/m2-decline.py"
