#!/bin/bash
# t10: Day-3 capture matrix on the 235B int8 TP8 (skip-load, exclusive GPUs): find a config where the 8-rank graph capture
# (decode + piecewise prefill) completes. Each run ~1.5-2 min; nothing loads real weights. faulthandler prints the Python
# frame at SIGBUS/SIGABRT (the first crash dumped core with no message).
# Usage: t10_capture_matrix.sh   (GPUs must be free)
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
cd $T/InfiniLM
Q=/private/zenghua/Qwen_Qwen3-235B-A22B-Instruct-2507-int8
A=$G/artifacts/int8-235b-capture-$(date +%Y%m%d-%H%M%S); mkdir -p "$A"; LED=$A/LEDGER.md
log() { echo "[$(date '+%T')] $*" | tee -a "$LED"; }
TRAPS='Aborted|core dumped|IllegalAddress|AcceleratorError|memory violation|Memory violation|terminate called|out of memory'
export HPCC_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
SHORT="Briefly explain why the sky is blue during the day."
if [ "$(ht-smi | grep -oE '[0-9]+/65536 MiB' | awk -F/ '$1>3000{c++} END{print c+0}')" != 0 ]; then log "GPUs busy -> abort"; exit 1; fi
# run <name> <num_blocks> <max_num_batched_tokens> <compile_max_seq> <AR backend> [extra env KEY=VALUE ...]
run() { local name=$1 nb=$2 mnbt=$3 maxseq=$4 ar=$5; shift 5
  local F=$A/$name.log; local t0=$(date +%s)
  env "$@" PYTHONFAULTHANDLER=1 INFINILM_MARS_GEMM_BACKEND=torch_async INFINI_COMPILE_MAX_SEQ=$maxseq \
    INFINI_MAX_NUM_BATCHED_TOKENS=$mnbt INFINI_FA_INGRAPH=decode INFINI_DECODE_GRAPH_DIAGNOSTICS=1 INFINILM_TP_AR_BACKEND=$ar \
    timeout 900 "$PY" examples/test_infer.py --model "$Q" --device mars --tp 8 --ep 1 --moe-ep-backend disabled \
    --enable-paged-attn --disable-prefix-caching --batch-size 1 --max-batch-size 1 --max-cache-len 16384 --num-blocks "$nb" \
    --max-new-tokens 32 --temperature 0 --dtype bfloat16 --prompt "$SHORT" --skip-load --enable-graph > "$F" 2>&1 &
  local pid=$!; local peak=0
  while kill -0 $pid 2>/dev/null; do local m=$(ht-smi | grep -oE '[0-9]+/65536 MiB' | head -1 | cut -d/ -f1); [ "${m:-0}" -gt "$peak" ] && peak=$m; sleep 2; done
  wait $pid; local rc=$?
  log "$name: rc=$rc wall=$(( $(date +%s)-t0 ))s peakGPU0=${peak}MiB resp=$(grep -ac '===Response===' "$F") traps=$(grep -acE "$TRAPS" "$F") $(grep -aoE 'device_segments=[0-9]+' "$F" | head -1) sel=$(grep -ac 'selected=true' "$F") $(grep -aoE 'total_time: [0-9.]+ ms' "$F" | tail -1) last='$(grep -av 'frame #' "$F" | grep -av '^\s*$' | tail -1 | cut -c1-80)' fh='$(grep -a -A3 'Fatal Python error' "$F" | grep -a 'File' | tail -1 | cut -c1-110)'"
}
log "=== capture matrix (235B int8 TP8 shapes, skip-load; AR x KV x chunk x compile-max-seq) ==="
run m1-nb1024-mnbt4096-ms1024-torch 1024 4096 1024 torch
run m2-nb1024-mnbt4096-ms1024-libinf 1024 4096 1024 libinfiniccl
run m3-nb512-mnbt4096-ms1024-torch 512 4096 1024 torch
run m4-nb512-mnbt2048-ms1024-torch 512 2048 1024 torch
run m5-nb512-mnbt2048-ms4096-torch 512 2048 4096 torch
run m6-nb512-mnbt2048-ms4096-libinf 512 2048 4096 libinfiniccl
run m7-nb512-mnbt4096-ms4096-torch 512 4096 4096 torch
log "MATRIX-DONE -> $A"
