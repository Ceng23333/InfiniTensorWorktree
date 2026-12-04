#!/bin/bash
# LOCKED vLLM baseline for tj-189 (vllm 0.30.0, host-direct), TP4 on GPUs 0-3, :8400.
# 16k ctx (Mooncake trace needs it), prefix caching OFF (parity with the candidate), gpu-memory-utilization GMU (default 0.90).
# Lock record: artifacts/baseline-lock-20261203-tj189.txt (write_baseline_lock.sh). Env: GMU, MAXLEN.
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
mkdir -p "$L"
# Pod /dev/shm is 64 MiB (no CAP_SYS_ADMIN to remount). The lead's proven workaround on this pod (Nov 26-27):
# LD_PRELOAD redirects POSIX shm segments to /tmp/w4a8-shm (overlay); sitecustomize skips the free-space check and
# fixes the Mars/upstream moe_kernel_quantize_input kwarg name. vLLM must NOT see the infinicore PYTHONPATH.
export SHM_SHIM=${SHM_SHIM:-/tmp/qwen-vllm-shm-py}
[ -f "$SHM_SHIM/sitecustomize.py" ] && [ -f /tmp/libshmredir.so ] || { echo "shm shim missing ($SHM_SHIM, /tmp/libshmredir.so)"; exit 4; }
mkdir -p /tmp/w4a8-shm
export LD_PRELOAD=/tmp/libshmredir.so${LD_PRELOAD:+:$LD_PRELOAD}
export PYTHONPATH="$SHM_SHIM"
export HPCC_VISIBLE_DEVICES=0,1,2,3 CUDA_VISIBLE_DEVICES=0,1,2,3
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-7200}
if [ -f "$L/serve-vllm-tp4.pid" ] && kill -0 "$(cat "$L/serve-vllm-tp4.pid")" 2>/dev/null; then
  echo "REFUSE: baseline already running (pid $(cat "$L/serve-vllm-tp4.pid")); stop it first"; exit 3
fi
setsid nohup /opt/conda/bin/vllm serve "$MODEL" \
  --served-model-name "$MODEL_NAME" \
  --port 8400 --tensor-parallel-size 4 --dtype bfloat16 \
  --max-model-len "${MAXLEN:-16384}" --gpu-memory-utilization "${GMU:-0.90}" \
  --no-enable-prefix-caching \
  > "$L/serve-vllm-tp4.log" 2>&1 < /dev/null &
echo $! > "$L/serve-vllm-tp4.pid"
echo "vLLM TP4 baseline pid $! at $(date '+%T') on GPUs 0-3 :8400 (maxlen=${MAXLEN:-16384} gmu=${GMU:-0.90} prefix-caching=off)"

