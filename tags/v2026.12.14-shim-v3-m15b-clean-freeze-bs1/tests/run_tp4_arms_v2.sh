#!/bin/bash
# TP4 arms v2 — DistConfig fixed (tp_device_ids only). BP then VL, sequential.
set -a; source /private/zenghua/worktrees-xstream-20261207/env_v3.sh; set +a
cd /private/zenghua/worktrees-xstream-20261207/shim-v3 || exit 1
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export MODEL_DIR=/private/zenghua/Qwen3-8B
export HCCL_SOCKET_IFNAME=eth0
unset BP_DECODE_ONLY
pkill -9 -f eval_8b_server 2>/dev/null; sleep 2
DARGS='{"general_qa": {"local_path": "/private/zenghua/evaldata/gsm8k200", "prompt_template": "{question}\nAnswer directly with the final numeric value only (a single number), no explanation.", "metric_list": ["BLEU", "Rouge"]}}'
GEN='{"max_tokens": 128, "temperature": 0}'

echo "=== leg BP-TP4 v2 $(date +%H:%M:%S) ==="
BP_TP=4 BP_DEVICE_IDS=0,1,2,3 \
EVAL_INFINILM_PAGED_LATENCY_OUT=$PWD/artifacts/m9/es_infinilm_paged_latency_tp4.json \
nohup "$PY" tests/eval_8b_server_infinilm_paged.py 8810 > logs/m9/es_legBP_TP4_server.log 2>&1 &
BPID=$!
READY=0
for i in $(seq 1 120); do grep -q "ready in" logs/m9/es_legBP_TP4_server.log 2>/dev/null && READY=1 && break; sleep 5; done
if [ "$READY" = "1" ]; then
  "$PY" -m evalscope.cli.cli eval \
    --model qwen3-8b-legBP-tp4 --api-url http://127.0.0.1:8810/v1 --api-key EMPTY \
    --datasets general_qa --dataset-args "$DARGS" \
    --generation-config "$GEN" --limit 10 \
    --work-dir $PWD/workdir/evalscope_legBP_TP4 > logs/m9/es_legBP_TP4.log 2>&1
  echo "leg BP-TP4 exit=$?"
else
  echo "BP-TP4 server never ready — see logs/m9/es_legBP_TP4_server.log"
fi
kill $BPID 2>/dev/null; sleep 5; pkill -9 -f eval_8b_server_infinilm_paged 2>/dev/null; sleep 3

echo "=== leg VL-TP4 $(date +%H:%M:%S) ==="
CUDA_VISIBLE_DEVICES=0,1,2,3 \
EVAL_VLLM_ARGS='{"tensor_parallel_size": 4, "dtype": "bfloat16", "enforce_eager": true, "gpu_memory_utilization": 0.85, "max_model_len": 4096}' \
EVAL_VLLM_LATENCY_OUT=$PWD/artifacts/m9/es_vllm_latency_tp4.json \
nohup "$PY" tests/eval_8b_server_vllm.py 8811 > logs/m9/es_legVL_TP4_server.log 2>&1 &
VLID=$!
READY=0
for i in $(seq 1 180); do grep -q "ready in" logs/m9/es_legVL_TP4_server.log 2>/dev/null && READY=1 && break; sleep 5; done
if [ "$READY" = "1" ]; then
  "$PY" -m evalscope.cli.cli eval \
    --model qwen3-8b-legVL-tp4 --api-url http://127.0.0.1:8811/v1 --api-key EMPTY \
    --datasets general_qa --dataset-args "$DARGS" \
    --generation-config "$GEN" --limit 10 \
    --work-dir $PWD/workdir/evalscope_legVL_TP4 > logs/m9/es_legVL_TP4.log 2>&1
  echo "leg VL-TP4 exit=$?"
else
  echo "VL-TP4 server never ready — see logs/m9/es_legVL_TP4_server.log"
fi
kill $VLID 2>/dev/null; sleep 5; pkill -9 -f eval_8b_server_vllm 2>/dev/null
echo TP4_ARMS_V2_DONE
