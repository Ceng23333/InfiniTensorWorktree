#!/bin/bash
# Stop the vLLM baseline (GPUs 0-3 :8400). SIGTERM the recorded pid; wait up to WAIT s; FORCE=1 for SIGKILL.
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
WAIT=${WAIT:-180}
if [ -f "$L/serve-vllm-tp4.pid" ]; then PIDS=$(cat "$L/serve-vllm-tp4.pid"); else PIDS=$(pgrep -f "[v]llm serve"); fi
[ -z "$PIDS" ] && { echo "baseline not running"; exit 0; }
# vllm forks engine cores; collect children too
KIDS=$(pgrep -P $PIDS | tr '\n' ' ')
for p in $PIDS $KIDS; do kill -0 "$p" 2>/dev/null && { echo "SIGTERM $p"; kill -TERM "$p" 2>/dev/null; }; done
for i in $(seq 1 "$WAIT"); do alive=0; for p in $PIDS; do kill -0 "$p" 2>/dev/null && alive=1; done; [ "$alive" = 0 ] && break; sleep 1; done
if [ "$alive" = 1 ]; then [ "${FORCE:-0}" = 1 ] && { for p in $PIDS $KIDS; do kill -9 "$p" 2>/dev/null; done; sleep 5; } || { echo "still alive; FORCE=1 to kill -9"; exit 1; }; fi
rm -f "$L/serve-vllm-tp4.pid"
# VLLM worker processes (EngineCore) may linger: sweep by pattern only after the parent is gone
for i in $(seq 1 30); do busy=$(ht-smi 2>/dev/null | grep -oE '[0-9]+/65536 MiB' | sed -n '1,4p' | awk -F/ '$1>3000{c++} END{print c+0}'); [ "$busy" = 0 ] && break; sleep 3; done
echo "baseline stopped; GPUs 0-3 busy=$busy after ~$((i*3))s"
