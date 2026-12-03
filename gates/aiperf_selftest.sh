#!/bin/bash
# aiperf selftest (synthetic 5-req trace) against whatever is serving on URL. Usage: aiperf_selftest.sh <url> [label]
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
URL=${1:?url}; LABEL=${2:-selftest}
ART=$G/artifacts/aiperf-$LABEL-$(date +%H%M%S); mkdir -p "$ART"
echo "[$(date '+%T')] selftest -> $ART"
timeout 900 "$AIPERF" profile --model "$MODEL_NAME" --endpoint-type chat --streaming --url "$URL" \
  --input-file "$G/traces/mooncake_smoke_p10_120s_s25.jsonl" --custom-dataset-type mooncake_trace --fixed-schedule \
  --tokenizer "$TOKENIZER_LOCAL" --tokenizer-trust-remote-code --use-legacy-max-tokens --max-workers 64 --request-timeout-seconds 1800 \
  --ui simple --artifact-dir "$ART" 2>&1 | grep -aE 'Request Error Rate|Output Token Throughput \(|Input Token Throughput|Request Throughput|Completed Requests|Benchmark Duration|Error|Traceback' | head -12
echo "rc=${PIPESTATUS[0]}  artifacts: $(ls "$ART" | tr '\n' ' ')"
[ -s "$ART/profile_export_aiperf.json" ] && "$PY" "$G/gate_metrics.py" "$ART" "$LABEL"
