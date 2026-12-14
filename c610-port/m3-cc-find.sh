#!/bin/bash
sudo -n docker exec c610-m3-oracle bash -c '
ls /usr/local/lib/python3.12/dist-packages/vllm/entrypoints/openai/chat_completion/
grep -rn "preprocess_chat" /usr/local/lib/python3.12/dist-packages/vllm/entrypoints/openai/chat_completion/ 2>/dev/null | grep -v pyc | head -6
grep -rln "v1/chat/completions" /usr/local/lib/python3.12/dist-packages/vllm/entrypoints/openai/ 2>/dev/null | grep -v pyc | head -4
'
