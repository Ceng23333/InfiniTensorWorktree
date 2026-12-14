#!/bin/bash
sudo -n docker exec c610-m3-oracle bash -c '
D=/usr/local/lib/python3.12/dist-packages/vllm/entrypoints/openai/chat_completion
grep -n -e "engine_prompts" -e "prompt_token_ids" $D/serving.py | head -10
echo ===ROUTER===
grep -n -e "engine_prompts" -e "prompt_token_ids" $D/api_router.py | head -8
'
