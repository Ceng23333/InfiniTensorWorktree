#!/bin/bash
# InfiniLM server, TP8 on all GPUs, :8300, host-direct on tj-189 (detached via setsid). For the 235B (int8 or BF16).
# Gate-aligned MoE config: --ep 1 --moe-ep-backend disabled (128 local experts/rank, intermediate-dim TP-sliced).
# Env: MODEL MAXB CACHELEN NBLOCKS MAXNEW MAXNBATCH INFINILM_EXTRA_ARGS, plus any INFINILM_* knob.
# 235B int8 gate config: MODEL=<235B-int8> INFINILM_MARS_GEMM_BACKEND=torch_async CACHELEN=16384 NBLOCKS=2048 MAXNEW=2048 MAXB=32
#                        [INFINILM_EXTRA_ARGS="--enable-graph" INFINI_COMPILE_MAX_SEQ=1024 INFINI_FA_INGRAPH=decode]
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
mkdir -p "$L"
export INFINI_MAX_NUM_BATCHED_TOKENS=${INFINI_MAX_NUM_BATCHED_TOKENS:-4096}
export HPCC_VISIBLE_DEVICES=${HPCC_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export INFINILM_MARS_ATEN_RESERVE_BYTES=${INFINILM_MARS_ATEN_RESERVE_BYTES:-2147483648}
MAXB=${MAXB:-8} MAXNEW=${MAXNEW:-128} EP=${EP:-1} MOE_EP_BACKEND=${MOE_EP_BACKEND:-disabled}
: "${MODEL:?set MODEL to the checkpoint dir}"
if [ -f "$L/serve-infinilm-tp8.pid" ] && kill -0 "$(cat "$L/serve-infinilm-tp8.pid")" 2>/dev/null; then
  echo "REFUSE: TP8 server already running (pid $(cat "$L/serve-infinilm-tp8.pid")); stop it first"; exit 3
fi
cd "$T/InfiniLM"
setsid nohup "$PY" python/infinilm/server/inference_server.py \
  --device mars --model "$MODEL" \
  --host 0.0.0.0 --port 8300 --tp 8 --ep "$EP" --moe-ep-backend "$MOE_EP_BACKEND" \
  --disable-prefix-caching --dtype bfloat16 --enable-paged-attn \
  --max-batch-size "$MAXB" --max-cache-len "${CACHELEN:-4096}" --num-blocks "${NBLOCKS:-512}" \
  --max-new-tokens "$MAXNEW" \
  ${INFINILM_EXTRA_ARGS:-} \
  > "$L/serve-infinilm-tp8.log" 2>&1 < /dev/null &
echo $! > "$L/serve-infinilm-tp8.pid"
echo "tp8 server pid $! at $(date '+%T') MODEL=$(basename $MODEL) MAXB=$MAXB CACHELEN=${CACHELEN:-4096} NBLOCKS=${NBLOCKS:-512} MAXNEW=$MAXNEW MNBT=$INFINI_MAX_NUM_BATCHED_TOKENS GEMM=${INFINILM_MARS_GEMM_BACKEND:-default} MOE=${INFINILM_MARS_MOE_BACKEND:-hcop} AR=${INFINILM_TP_AR_BACKEND:-infiniccl} EXTRA='${INFINILM_EXTRA_ARGS:-}'"
