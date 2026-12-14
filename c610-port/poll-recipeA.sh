#!/bin/bash
# Poll Recipe A: bring-up + TP4 startup gates. Bounded ~10 min.
FX=/home/admin01/workspace_c610/shim-freeze-20261214
for i in $(seq 1 60); do
  sleep 10
  if curl -sf -m 3 http://127.0.0.1:8894/health >/dev/null 2>&1; then
    echo "READY after ~$((i*10))s"; break
  fi
  if ! sudo -n docker ps --filter name=c610-recipea-gg --format '{{.Names}}' 2>/dev/null | grep -q .; then
    echo "CONTAINER DIED after ~$((i*10))s"; break
  fi
done
curl -sf -m 3 http://127.0.0.1:8894/health >/dev/null 2>&1 && echo HEALTH-OK || echo HEALTH-FAIL
echo "--- rank inits (expect 4) ---"
grep -c "SHIM_TP_RANK_INIT" $FX/gg_serve_c610.log || true
grep -e "SHIM_TP_RANK_INIT" $FX/gg_serve_c610.log | head -4
echo "--- GG gates ---"
grep -e "G-A " -e "G-B " -e "G-C " -e "TP_GENERIC" $FX/gg_serve_c610.log | head -16
echo "--- tail ---"
tail -8 $FX/gg_serve_c610.log
