#!/bin/bash
# vLLM 0.30 TP8 on all 8 GPUs (:8400) for the 235B, BF16 or int8 checkpoint. Host-direct, pod shm shim inside.
# Usage: serve_vllm_tp8.sh <model_dir> [gmu=0.92] [maxlen=16384] [max_num_batched_tokens=4096] [served_name]
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
MDIR=${1:?model dir}; GMU=${2:-0.92}; MAXLEN=${3:-16384}; MNBT=${4:-4096}; NAME=${5:-Qwen3-235B-A22B-Instruct-2507}
export SHM_SHIM=${SHM_SHIM:-/tmp/qwen-vllm-shm-py}
[ -f "$SHM_SHIM/sitecustomize.py" ] && [ -f /tmp/libshmredir.so ] || { echo "shm shim missing"; exit 4; }
mkdir -p /tmp/w4a8-shm
export LD_PRELOAD=/tmp/libshmredir.so${LD_PRELOAD:+:$LD_PRELOAD}
export PYTHONPATH="$SHM_SHIM"
export HPCC_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-7200}
if [ -f "$L/serve-vllm-tp8.pid" ] && kill -0 "$(cat "$L/serve-vllm-tp8.pid")" 2>/dev/null; then
  echo "REFUSE: a TP8 server is already running (pid $(cat "$L/serve-vllm-tp8.pid"))"; exit 3
fi
setsid nohup /opt/conda/bin/vllm serve "$MDIR" \
  --served-model-name "$NAME" \
  --port 8400 --tensor-parallel-size 8 --dtype auto \
  --max-model-len "$MAXLEN" --gpu-memory-utilization "$GMU" --max-num-batched-tokens "$MNBT" \
  --no-enable-prefix-caching \
  > "$L/serve-vllm-tp8.log" 2>&1 < /dev/null &
echo $! > "$L/serve-vllm-tp8.pid"
echo "vLLM TP8 pid $! at $(date '+%T') model=$(basename "$MDIR") gmu=$GMU maxlen=$MAXLEN mnbt=$MNBT :8400"

