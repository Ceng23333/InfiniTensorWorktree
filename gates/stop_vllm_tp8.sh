#!/bin/bash
# Stop the vLLM TP8 server (:8400, all 8 GPUs): SIGTERM the recorded pid (+children), wait up to WAIT s, then wait for GPU drain.
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
WAIT=${WAIT:-300}
PIDS=$(cat "$L/serve-vllm-tp8.pid" 2>/dev/null); [ -z "$PIDS" ] && PIDS=$(pgrep -f "[v]llm serve")
[ -z "$PIDS" ] && { echo "no TP8 server running"; exit 0; }
KIDS=$(pgrep -P $PIDS | tr '\n' ' ')
for p in $PIDS $KIDS; do kill -0 "$p" 2>/dev/null && { echo "SIGTERM $p"; kill -TERM "$p" 2>/dev/null; }; done
for i in $(seq 1 "$WAIT"); do alive=0; for p in $PIDS; do kill -0 "$p" 2>/dev/null && alive=1; done; [ "$alive" = 0 ] && break; sleep 1; done
if [ "$alive" = 1 ]; then [ "${FORCE:-0}" = 1 ] && { for p in $PIDS $KIDS; do kill -9 "$p" 2>/dev/null; done; sleep 5; } || { echo "still alive after ${WAIT}s; FORCE=1 to kill -9"; exit 1; }; fi
rm -f "$L/serve-vllm-tp8.pid"
for i in $(seq 1 60); do busy=$(ht-smi 2>/dev/null | grep -oE '[0-9]+/65536 MiB' | awk -F/ '$1>3000{c++} END{print c+0}'); [ "$busy" = 0 ] && break; sleep 3; done
echo "TP8 stopped; GPUs >3GB: $busy after ~$((i*3))s; mem: $(ht-smi | grep -oE '[0-9]+/65536 MiB' | tr '\n' ' ')"

