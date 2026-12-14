#!/bin/bash
FX=/home/admin01/workspace_c610/shim-freeze-20261214
C=$FX/refined/repo/InfiniLM/python/infinilm/llm/llm.py
echo ===PATCH-IN-FILE===
grep -n PREPEND_BOS $C | head -3
echo ===SERVER-ENV===
sudo -n docker exec c610-m3-boot bash -c "cat /proc/1/environ | tr '\0' '\n' | grep -e PREPEND -e M3DBG2 -e SURFACE" 2>/dev/null | head -4
echo ===WORKER-ENV===
sudo -n docker exec c610-m3-boot bash -c "cat /proc/64/environ | tr '\0' '\n' | grep -e PREPEND -e M3DBG2" 2>/dev/null | head -3
