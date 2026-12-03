#!/bin/bash
# InfiniLM candidate server, TP4 on GPUs 4-7, :8300, host-direct on tj-189 (detached via setsid).
# Gate-aligned MoE config: --ep 1 --moe-ep-backend disabled (128 local experts/rank; the Mars bridge passes no expert_map).
# Env: MAXB CACHELEN NBLOCKS MAXNEW EP MOE_EP_BACKEND INFINILM_EXTRA_ARGS, plus any INFINILM_* knob.
# Gate config: INFINILM_MARS_GEMM_BACKEND=torch_async CACHELEN=16384 NBLOCKS=1024 MAXNEW=2048 MAXB=32
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
mkdir -p "$L"
export INFINI_MAX_NUM_BATCHED_TOKENS=${INFINI_MAX_NUM_BATCHED_TOKENS:-4096}
export HPCC_VISIBLE_DEVICES=4,5,6,7 CUDA_VISIBLE_DEVICES=4,5,6,7
export INFINILM_MARS_ATEN_RESERVE_BYTES=${INFINILM_MARS_ATEN_RESERVE_BYTES:-2147483648}
MAXB=${MAXB:-8} MAXNEW=${MAXNEW:-128} EP=${EP:-1} MOE_EP_BACKEND=${MOE_EP_BACKEND:-disabled}
# refuse to double-launch
if [ -f "$L/serve-infinilm-tp4.pid" ] && kill -0 "$(cat "$L/serve-infinilm-tp4.pid")" 2>/dev/null; then
  echo "REFUSE: candidate already running (pid $(cat "$L/serve-infinilm-tp4.pid")); stop it first"; exit 3
fi
cd "$T/InfiniLM"
setsid nohup "$PY" python/infinilm/server/inference_server.py \
  --device mars --model "$MODEL" \
  --host 0.0.0.0 --port 8300 --tp 4 --ep "$EP" --moe-ep-backend "$MOE_EP_BACKEND" \
  --disable-prefix-caching --dtype bfloat16 --enable-paged-attn \
  --max-batch-size "$MAXB" --max-cache-len "${CACHELEN:-4096}" --num-blocks "${NBLOCKS:-512}" \
  --max-new-tokens "$MAXNEW" \
  ${INFINILM_EXTRA_ARGS:-} \
  > "$L/serve-infinilm-tp4.log" 2>&1 < /dev/null &
echo $! > "$L/serve-infinilm-tp4.pid"
echo "candidate pid $! at $(date '+%T') MAXB=$MAXB CACHELEN=${CACHELEN:-4096} NBLOCKS=${NBLOCKS:-512} MAXNEW=$MAXNEW GEMM=${INFINILM_MARS_GEMM_BACKEND:-default} MOE=${INFINILM_MARS_MOE_BACKEND:-hcop} AR=${INFINILM_TP_AR_BACKEND:-infiniccl} EXTRA='${INFINILM_EXTRA_ARGS:-}'"
