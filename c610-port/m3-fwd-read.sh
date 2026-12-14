#!/bin/bash
sudo -n docker exec c610-m3-boot bash -c '
sed -n 519,540p /opt/vllm_minicpm5/vllm_minicpm5/model.py
'
