#!/bin/bash
# LOCKED vLLM baseline for tj-189 (vllm 0.30.0, host-direct), TP4 on GPUs 0-3, :8400.
# 16k ctx (Mooncake trace needs it), prefix caching OFF (parity with the candidate), gpu-memory-utilization GMU (default 0.90).
# Lock record: artifacts/baseline-lock-20261203-tj189.txt (write_baseline_lock.sh). Env: GMU, MAXLEN.
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
mkdir -p "$L"
export HPCC_VISIBLE_DEVICES=0,1,2,3 CUDA_VISIBLE_DEVICES=0,1,2,3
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
