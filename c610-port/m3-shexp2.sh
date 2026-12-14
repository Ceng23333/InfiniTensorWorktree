#!/bin/bash
sudo -n docker exec c610-m3-oracle bash -c '
F=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/runner/shared_experts.py
grep -n "def " $F
echo ===CALLSITE===
F2=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/layer.py
grep -n -e "_shared_experts" -e "shared_out" -e "routed_out" $F2 | head -14
'
