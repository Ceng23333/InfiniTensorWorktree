#!/bin/bash
sudo -n docker exec c610-m3-oracle bash -c '
sed -n 263,300p /usr/local/lib/python3.12/dist-packages/vllm_omni/entrypoints/openai/serving_chat.py
'
