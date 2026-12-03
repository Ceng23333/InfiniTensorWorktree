#!/bin/bash
# Lever 1a — HCCL-in-graph replay repro runner, host-direct on tj-189, GPUs 4-7. Arms: proc_torch thread_tg thread_raw thread_raw_tl
# Usage: t6_run_repro.sh ["arm list"] [port=29711]   env: REPLAYS=31 ITERS=3. Logs: logs/t6-hccl-repro/<arm>.log
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
L=$G/logs/t6-hccl-repro; mkdir -p "$L"
ARMS=${1:-"proc_torch thread_tg thread_raw thread_raw_tl"}
PORT=${2:-29711}
if pgrep -af 'test_infer|multiprocessing.spawn|t6_hccl_graph_repro|inference_server.py' | grep -q .; then
  echo "BUSY: harness/spawn/repro/server live — not starting."; pgrep -af 'test_infer|spawn|repro|inference_server' | cut -c1-120; exit 3
fi
[ -s "$G/t6_hccl_graph_repro.py" ] || { echo "missing $G/t6_hccl_graph_repro.py"; exit 2; }
"$PY" -m py_compile "$G/t6_hccl_graph_repro.py" || { echo "py_compile FAILED"; exit 2; }
export HPCC_VISIBLE_DEVICES=${GPUS:-4,5,6,7} CUDA_VISIBLE_DEVICES=${GPUS:-4,5,6,7}
echo "=== time === $(date '+%F %T')"
for ARM in $ARMS; do
  echo "=== ARM $ARM  $(date '+%T') ==="
  timeout "${TMO:-420}" "$PY" "$G/t6_hccl_graph_repro.py" "$ARM" --port "$PORT" --replays "${REPLAYS:-31}" --iters "${ITERS:-3}" > "$L/$ARM.log" 2>&1
  rc=$?
  # orphan guard: only this run's spawn children, bracket form (F10). Not during ctx creation: they are gone or stuck in ioctl -> leave them.
  pkill -9 -f "[t]6_hccl_graph_repro.py" 2>/dev/null; sleep 4
  echo "rc=$rc"
  grep -aE 'RESULT|FAIL|STUCK|WRONG|FAULT|CAPTURE FAILED|ARM .* DONE|Error|error|bootstrap|comm init' "$L/$ARM.log" | grep -av 'Warning' | head -12 | cut -c1-200
done
echo "=== GPU mem (MiB used) ==="; ht-smi 2>/dev/null | grep -oE '[0-9]+/65536 MiB' | tr '\n' ' '; echo
echo "=== time === $(date '+%F %T')"
