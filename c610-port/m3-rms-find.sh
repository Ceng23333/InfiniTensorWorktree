#!/bin/bash
D=/home/admin01/workspace_c610/shim-freeze-20261214/refined/repo/vendored_vllm
grep -rn "class RMSNorm" $D | head -4
echo ===DEF===
F=$(grep -rln "class RMSNorm" $D | head -1)
grep -n -A24 "class RMSNorm" $F | head -30
