#!/bin/bash
curl -sf -m 3 http://127.0.0.1:18191/health >/dev/null && echo ORACLE-UP || echo ORACLE-DOWN
sudo -n docker start c610-m3-oracle >/dev/null 2>&1 || true
sleep 8
sudo -n docker exec c610-m3-oracle bash -c '
echo STOCKDBG_COUNT=$(grep -c STOCKDBG /opt/vllm_minicpm5/vllm_minicpm5/model.py)
echo DLC_COUNT=$(grep -c _dlc /opt/vllm_minicpm5/vllm_minicpm5/model.py)
echo ANCHOR_COUNT=$(grep -c ANCHOR /usr/local/lib/python3.12/dist-packages/vllm/entrypoints/openai/chat_completion/serving.py)
'
