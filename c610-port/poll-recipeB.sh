#!/bin/bash
# Poll Recipe B health + gates. Bounded: 7 min.
FX=/home/admin01/workspace_c610/shim-freeze-20261214
for i in $(seq 1 42); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:8895/health >/dev/null 2>&1; then
    echo "READY after ~$((i*10))s"; break
  fi
  if ! sudo -n docker ps --filter name=c610-recipeb-hf --format '{{.Names}}' 2>/dev/null | grep -q .; then
    echo "CONTAINER DIED after ~$((i*10))s"; break
  fi
done
curl -sf -m 3 http://127.0.0.1:8895/health >/dev/null 2>&1 && echo HEALTH-OK || echo HEALTH-FAIL
echo "--- gates ---"
grep -e "instance H" -e "ShimInferEngine ready" -e "HF-bound" -e "instance=hf" $FX/gb_serve_c610.log | head -8
echo "--- tail ---"
tail -6 $FX/gb_serve_c610.log
