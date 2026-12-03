#!/bin/bash
# Mooncake-trace aiperf gate run against ONE server (tj-189: aiperf 0.13 cp312 venv, local tokenizer copy).
# Usage: mooncake_gate.sh <label> <url> [trace=jsonl] [stream=1|0]   (default trace = the 148-req gate window)
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
LABEL=${1:?label}; URL=${2:?url}
TRACE=${3:-$G/traces/mooncake_gate_p10_120s_s5.jsonl}
STREAM=${4:-1}
ART=$G/artifacts/mooncake-gate-20261203/$LABEL-$(date +%H%M%S)
mkdir -p "$ART"
SFLAG=""; [ "$STREAM" = 1 ] && SFLAG="--streaming"
echo "[$(date '+%T')] gate run label=$LABEL url=$URL trace=$(basename "$TRACE") stream=$STREAM -> $ART"
timeout "${GATE_TMO:-7200}" "$AIPERF" profile \
  --model "$MODEL_NAME" --endpoint-type chat $SFLAG --url "$URL" \
  --input-file "$TRACE" --custom-dataset-type mooncake_trace --fixed-schedule \
  --tokenizer "$TOKENIZER_LOCAL" --tokenizer-trust-remote-code \
  --use-legacy-max-tokens --max-workers 64 --request-timeout-seconds 3600 \
  --ui simple --artifact-dir "$ART" > "$ART/aiperf_console.txt" 2>&1
rc=$?
echo "[$(date '+%T')] aiperf rc=$rc"
"$PY" "$G/gate_metrics.py" "$ART" "$LABEL" || { echo "metrics parse failed; console tail:"; tail -15 "$ART/aiperf_console.txt"; }
exit $rc
