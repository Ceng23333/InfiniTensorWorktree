#!/bin/bash
# Stop the InfiniLM candidate (GPUs 4-7 :8300). Waits for GPU memory to drain; NEVER kills during weight load / ctx creation
# unless FORCE=1 (the mars queue-block ioctl is uninterruptible -> zombie + soft lockup: what killed metax-9).
# Default = SIGTERM the recorded pid, then wait up to WAIT s for the process to exit.
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
WAIT=${WAIT:-180}
if [ ! -f "$L/serve-infinilm-tp4.pid" ]; then echo "no pid file"; PIDS=$(pgrep -f "[i]nference_server.py --device mars"); else PIDS=$(cat "$L/serve-infinilm-tp4.pid"); fi
[ -z "$PIDS" ] && { echo "candidate not running"; exit 0; }
for p in $PIDS; do kill -0 "$p" 2>/dev/null && { echo "SIGTERM $p ($(ps -o etime= -p $p | tr -d ' ') up)"; kill -TERM "$p"; }; done
for i in $(seq 1 "$WAIT"); do
  alive=0; for p in $PIDS; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ "$alive" = 0 ] && break; sleep 1
done
if [ "$alive" = 1 ]; then
  echo "still alive after ${WAIT}s"; if [ "${FORCE:-0}" = 1 ]; then echo "FORCE: SIGKILL"; for p in $PIDS; do kill -9 "$p"; done; sleep 5; else
    echo "NOT killed (set FORCE=1 only if you are certain it is not in ctx/weight-load — check: ps -o stat= -p $PIDS; ht-smi)"; exit 1; fi
fi
rm -f "$L/serve-infinilm-tp4.pid"
for i in $(seq 1 30); do busy=$(ht-smi 2>/dev/null | grep -oE '[0-9]+/65536 MiB' | sed -n '5,8p' | awk -F/ '$1>3000{c++} END{print c+0}'); [ "$busy" = 0 ] && break; sleep 3; done
echo "candidate stopped; GPUs 4-7 busy=$busy after ~$((i*3))s; ht-smi procs: $(ht-smi 2>/dev/null | sed -n '/Process:/,/End of Log/p' | grep -cE '^\|  [4-7] ')"
