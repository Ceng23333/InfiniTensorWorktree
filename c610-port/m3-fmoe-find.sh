#!/bin/bash
sudo -n docker start c610-m3-oracle >/dev/null 2>&1 || true
sleep 8
sudo -n docker exec c610-m3-oracle bash -c '
F=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/layer.py
grep -n -e "shared_experts" -e "def forward" $F | head -20
'
