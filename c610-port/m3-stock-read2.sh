#!/bin/bash
sudo -n docker exec c610-m3-oracle bash -c '
F=/opt/vllm_minicpm5/vllm_minicpm5/model.py
sed -n 536,566p $F
echo ===CAUSALM===
grep -n -e "class MiniCPM5MoEForCausalLM" -e "def compute_logits" -e "logits_processor" -e "self.lm_head" $F | head -8
'
