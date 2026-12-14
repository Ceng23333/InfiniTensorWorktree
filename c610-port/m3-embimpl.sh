#!/bin/bash
sudo -n docker exec c610-m3-boot bash -c '
grep -n -A6 "def embed_input_ids" /opt/vllm_minicpm5/vllm_minicpm5/model.py | head -10
'
