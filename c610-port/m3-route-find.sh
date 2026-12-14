#!/bin/bash
sudo -n docker exec c610-m3-oracle bash -c '
grep -rln "v1/chat/completions" /usr/local/lib/python3.12/dist-packages/vllm/entrypoints /usr/local/lib/python3.12/dist-packages/vllm_omni/entrypoints 2>/dev/null | head -6
echo ---
grep -rn "serving_chat\|OpenAIServingChat" /usr/local/lib/python3.12/dist-packages/vllm/entrypoints/openai/api_server.py 2>/dev/null | head -6
'
