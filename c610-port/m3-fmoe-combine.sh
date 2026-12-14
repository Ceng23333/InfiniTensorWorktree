#!/bin/bash
sudo -n docker exec c610-m3-oracle bash -c '
F=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/layer.py
sed -n 1235,1300p $F
'
