#!/bin/bash
# M1 poll: vLLM readiness (30 min budget — 30 GB weights + graph capture).
FX=/home/admin01/workspace_c610/shim-freeze-20261214
for i in $(seq 1 90); do
  sleep 20
  if curl -sf --noproxy '*' -m 5 http://127.0.0.1:18190/v1/models 2>/dev/null | grep -q MiniCPM5-16A3; then
    echo "READY after ~$((i*20))s"; break
  fi
  if ! sudo -n docker ps --filter name=c610-m1-vllm --format '{{.Names}}' 2>/dev/null | grep -q .; then
    echo "CONTAINER DIED after ~$((i*20))s"; break
  fi
done
curl -sf --noproxy '*' -m 5 http://127.0.0.1:18190/v1/models 2>/dev/null | grep -q MiniCPM5-16A3 && echo READY-OK || echo READY-FAIL
echo "--- serve log tail ---"
tail -8 $FX/m1_vllm_serve.log
