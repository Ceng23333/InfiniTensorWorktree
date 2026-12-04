#!/bin/bash
# Write the baseline lock record for tj-189 (run once the baseline is up). Output: artifacts/baseline-lock-20261203-tj189.txt
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
A=$G/artifacts/baseline-lock-20261203-tj189.txt; mkdir -p "$G/artifacts"
{
  echo "# Baseline lock 鈥?tj-189 vLLM TP4 鈥?$(date '+%F %T')"
  echo "host: $(hostname)  driver: $(cat /sys/module/mars/version 2>/dev/null)  hpcc: $(ls -d /opt/hpcc-* | tr '\n' ' ')"
  echo "python: $($PY --version 2>&1)"
  "$PY" -m pip list --format=freeze 2>/dev/null | grep -iE '^(vllm|vllm-mars|vllm_mars|hcoplib|torch|triton|transformers|numpy|aiperf)==' 
  echo "libhccl: $(strings /opt/hpcc/lib/libhccl.so | grep -oE 'HCCL version [0-9.]+' | head -1)"
  echo "model: $MODEL"
  echo "config sha256: $(sha256sum "$MODEL/config.json" | cut -c1-16)"
  echo "weights: $(du -sh "$MODEL" 2>/dev/null | cut -f1) shards=$(ls "$MODEL"/*.safetensors 2>/dev/null | wc -l)"
  echo "flags: vllm serve TP4 --max-model-len ${MAXLEN:-16384} --gpu-memory-utilization ${GMU:-0.90} --no-enable-prefix-caching --dtype bfloat16"
  echo "aiperf: $($AIPERF --version 2>&1 | tail -1)  tokenizer: $TOKENIZER_LOCAL"
  echo "gate trace: $(sha256sum "$G/traces/mooncake_gate_p10_120s_s5.jsonl" | cut -c1-16) ($(wc -l < "$G/traces/mooncake_gate_p10_120s_s5.jsonl") reqs)  smoke: $(wc -l < "$G/traces/mooncake_smoke_p10_120s_s25.jsonl") reqs"
  echo "served: $(curl -s -m 5 http://127.0.0.1:8400/v1/models | head -c 200)"
} > "$A"
cat "$A"

