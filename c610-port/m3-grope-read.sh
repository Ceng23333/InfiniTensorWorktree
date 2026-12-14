#!/bin/bash
sudo -n docker exec c610-m3-boot bash -c '
F=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/rotary_embedding/__init__.py
grep -n -B3 -A18 "Phi3LongRoPE" $F | head -40
'
