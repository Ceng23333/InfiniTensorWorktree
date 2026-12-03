#!/bin/bash
# One TP4 graph-mode harness run, host-direct on tj-189 (the campaign's tp4_graph_one.sh).
# Usage: tp4_graph_one.sh <B=1|8>   env: AR (=INFINILM_TP_AR_BACKEND, default torch), TAG, EXTRA, GATE_TIMEOUT
# Default env = the config that went 1/11 on metax-9: torch_async GEMM, FA in-graph, torch ProcessGroupNCCL hook.
set -uo pipefail
B=${1:-1}
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
mkdir -p "$L"
cd "$T/InfiniLM"
export HPCC_VISIBLE_DEVICES=${HPCC_VISIBLE_DEVICES:-4,5,6,7} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}
export INFINILM_MARS_GEMM_BACKEND=${INFINILM_MARS_GEMM_BACKEND:-torch_async}
export INFINI_FA_INGRAPH=${INFINI_FA_INGRAPH:-decode}
export INFINI_DECODE_GRAPH_DIAGNOSTICS=${INFINI_DECODE_GRAPH_DIAGNOSTICS:-1}
export INFINILM_TP_AR_BACKEND=${AR:-${INFINILM_TP_AR_BACKEND:-torch}}
if [ "$B" = 1 ]; then P="Briefly explain why the sky is blue during the day."; else P=$(cat "$G/amplified_prompt.txt"); fi
TAG=${TAG:-graph-b$B-$(echo "$INFINILM_TP_AR_BACKEND" | tr -d ,)}; F=$L/$TAG-$(date +%H%M%S).log
echo "[$(date '+%T')] $TAG start (AR=$INFINILM_TP_AR_BACKEND GEMM=$INFINILM_MARS_GEMM_BACKEND EXTRA='${EXTRA:-}')"
t0=$(date +%s)
timeout "${GATE_TIMEOUT:-1500}" "$PY" examples/test_infer.py --model "$MODEL" --device mars --tp 4 --ep 1 --moe-ep-backend disabled \
  --enable-paged-attn --disable-prefix-caching --batch-size "$B" --max-batch-size "$B" --max-cache-len 4096 --num-blocks 512 \
  --max-new-tokens 32 --temperature 0 --dtype bfloat16 --enable-graph --prompt "$P" ${EXTRA:-} > "$F" 2>&1
rc=$?; dt=$(( $(date +%s) - t0 ))
echo "[$(date '+%T')] $TAG: rc=$rc wall=${dt}s anchors=$(grep -ac 'sky appears blue' "$F") traps=$(grep -acE 'Aborted|core dumped|IllegalAddress|AcceleratorError|memory violation|Memory violation|terminate called' "$F") $(grep -aoE 'total_time: [0-9.]+ ms' "$F" | tail -1) seg=$(grep -aoE 'device_segments=[0-9]+' "$F" | head -1) ib=$(grep -ac 'Packet type error' "$F") sel=$(grep -ac 'selected=true' "$F") kernel=$(grep -aoE 'trapping: kernel name: [^ ]+' "$F" | head -1 | cut -c22-80) log=$F"
exit $rc
