#!/bin/bash
# Golden gates with REAL weights, host-direct on tj-189. Modes are the campaign contract (run_gate_skipload.sh minus --skip-load).
# Usage: run_gate.sh <tp1-static|tp4-paged-b1|tp4-paged-b8>
# Env: EXTRA (extra test_infer args, e.g. "--enable-graph"), TAG (log label), GATE_TIMEOUT (s, default 1800).
# Pass = rc 0, responses == batch, anchors ("sky appears blue") == batch, traps == 0.
set -uo pipefail
MODE="${1:?mode required: tp1-static | tp4-paged-b1 | tp4-paged-b8}"
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
mkdir -p "$L"
cd "$T/InfiniLM"
TAG=${TAG:-$MODE}; F=$L/$TAG-$(date +%H%M%S).log
SHORT="Briefly explain why the sky is blue during the day."
case "$MODE" in
  tp1-static)
    export HPCC_VISIBLE_DEVICES=${HPCC_VISIBLE_DEVICES:-4} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4}
    set -- --model "$MODEL" --device mars --tp 1 --ep 1 --moe-ep-backend disabled \
      --attn static-attn --disable-prefix-caching --batch-size 1 --max-batch-size 1 --max-cache-len 1024 \
      --max-new-tokens 32 --temperature 0 --dtype bfloat16 --prompt "$SHORT" ;;
  tp4-paged-b1)
    export HPCC_VISIBLE_DEVICES=${HPCC_VISIBLE_DEVICES:-4,5,6,7} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}
    set -- --model "$MODEL" --device mars --tp 4 --ep 1 --moe-ep-backend disabled \
      --enable-paged-attn --disable-prefix-caching --batch-size 1 --max-batch-size 1 --max-cache-len 4096 --num-blocks 512 \
      --max-new-tokens 32 --temperature 0 --dtype bfloat16 --prompt "$SHORT" ;;
  tp4-paged-b8)
    export HPCC_VISIBLE_DEVICES=${HPCC_VISIBLE_DEVICES:-4,5,6,7} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}
    PROMPT=$(cat "$G/amplified_prompt.txt")
    set -- --model "$MODEL" --device mars --tp 4 --ep 1 --moe-ep-backend disabled \
      --enable-paged-attn --disable-prefix-caching --batch-size 8 --max-batch-size 8 --max-cache-len 4096 --num-blocks 512 \
      --max-new-tokens 32 --temperature 0 --dtype bfloat16 --prompt "$PROMPT" ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
echo "[$(date '+%T')] $TAG start: $PY examples/test_infer.py ${EXTRA:-} (log $F)"
t0=$(date +%s)
timeout "${GATE_TIMEOUT:-1800}" "$PY" examples/test_infer.py "$@" ${EXTRA:-} > "$F" 2>&1
rc=$?; dt=$(( $(date +%s) - t0 ))
echo "[$(date '+%T')] $TAG: rc=$rc wall=${dt}s responses=$(grep -ac '===Response===' "$F") anchors=$(grep -ac 'sky appears blue' "$F") traps=$(grep -acE 'Aborted|core dumped|IllegalAddress|AcceleratorError|memory violation|Memory violation|terminate called' "$F") $(grep -aoE 'total_time: [0-9.]+ ms' "$F" | tail -1) $(grep -aoE 'device_segments=[0-9]+' "$F" | head -1) ib=$(grep -ac 'Packet type error' "$F") log=$F"
exit $rc
