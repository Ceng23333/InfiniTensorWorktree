#!/bin/bash
# Stop the InfiniLM TP8 server (all GPUs, :8300). SIGTERM the recorded pid, wait up to WAIT s, then wait for ALL GPUs to
# drain. NEVER kills during weight load / ctx creation unless FORCE=1 (the mars queue-block ioctl is uninterruptible).
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
WAIT=${WAIT:-300}
if [ -f "$L/serve-infinilm-tp8.pid" ]; then PIDS=$(cat "$L/serve-infinilm-tp8.pid"); else PIDS=$(pgrep -f "[i]nference_server.py --device mars .*--tp 8"); fi
[ -z "$PIDS" ] && { echo "tp8 server not running"; exit 0; }
for p in $PIDS; do kill -0 "$p" 2>/dev/null && { echo "SIGTERM $p ($(ps -o etime= -p $p | tr -d ' ') up)"; kill -TERM "$p"; }; done
alive=1
for i in $(seq 1 "$WAIT"); do
  alive=0; for p in $PIDS; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ "$alive" = 0 ] && break; sleep 1
done
if [ "$alive" = 1 ]; then
  echo "still alive after ${WAIT}s"; if [ "${FORCE:-0}" = 1 ]; then echo "FORCE: SIGKILL"; for p in $PIDS; do kill -9 "$p"; done; sleep 5; else
    echo "NOT killed (FORCE=1 only if certain it is not in ctx/weight-load: ps -o stat= -p $PIDS; ht-smi)"; exit 1; fi
fi
rm -f "$L/serve-infinilm-tp8.pid"
busy=8
for i in $(seq 1 60); do busy=$(ht-smi 2>/dev/null | grep -oE '[0-9]+/65536 MiB' | awk -F/ '$1>3000{c++} END{print c+0}'); [ "$busy" = 0 ] && break; sleep 3; done
echo "tp8 server stopped; GPUs busy(>3GB)=$busy after ~$((i*3))s; mem: $(ht-smi | grep -oE '[0-9]+/65536 MiB' | tr '\n' ' ')"
[ "$busy" = 0 ]
