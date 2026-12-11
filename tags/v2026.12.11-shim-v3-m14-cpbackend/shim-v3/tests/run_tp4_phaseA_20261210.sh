#!/bin/bash
set -u
# TP4 campaign phase A: BP-TP4 + VL-TP4 fiducial cells (proven entries), latency JSONs to matrix dir
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export MODEL_DIR=/private/zenghua/Qwen3-8B
export HCCL_SOCKET_IFNAME=eth0
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
MDIR=$W/artifacts/m9/matrix_full_20261210
mkdir -p $MDIR
DARGS='{"general_qa": {"local_path": "/private/zenghua/evaldata/gsm8k200", "prompt_template": "{question}\nAnswer directly with the final numeric value only (a single number), no explanation.", "metric_list": ["BLEU", "Rouge"]}}'
wait_ready () { local READY=0; for i in $(seq 1 120); do
  grep -q "ready in" "$1" 2>/dev/null && { READY=1; break; }
  kill -0 "$2" 2>/dev/null || break; sleep 5; done; [ "$READY" = "1" ]; }
collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0
  local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
stop_server () { local TREE; TREE=$(collect_tree "$1")
  kill "$1" 2>/dev/null; sleep 5; kill -9 "$1" 2>/dev/null
  local c; for c in $TREE; do kill -9 "$c" 2>/dev/null; done; sleep 2
  pkill -9 -f 'VLLM::' 2>/dev/null; }

echo "=== BP-TP4 fid128 $(date +%H:%M:%S) ==="
pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
BP_TP=4 BP_DEVICE_IDS=0,1,2,3 EVAL_INFINILM_PAGED_LATENCY_OUT=$MDIR/BP_TP4_fid128.latency.json \
  nohup $PY tests/eval_8b_server_infinilm_paged.py 8810 > logs/m9/matrix_full/BP_TP4_fid128_server.log 2>&1 &
BPID=$!
if wait_ready logs/m9/matrix_full/BP_TP4_fid128_server.log $BPID; then
  $PY -m evalscope.cli.cli eval --model qwen3-8b-matrixBP-tp4 --api-url http://127.0.0.1:8810/v1 --api-key EMPTY \
    --datasets general_qa --dataset-args "$DARGS" \
    --generation-config '{"max_tokens": 128, "temperature": 0}' --limit 10 --eval-batch-size 1 \
    --timeout 900 --work-dir $PWD/workdir/matrix_BP_TP4_fid128 > logs/m9/matrix_full/BP_TP4_fid128.log 2>&1
  echo "BP-TP4 eval exit=$?"
else
  echo "BP-TP4 NOT READY"; tail -15 logs/m9/matrix_full/BP_TP4_fid128_server.log
fi
stop_server $BPID; sleep 2

echo "=== VL-TP4 fid128 $(date +%H:%M:%S) ==="
pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
CUDA_VISIBLE_DEVICES=0,1,2,3 \
EVAL_VLLM_ARGS='{"tensor_parallel_size": 4, "dtype": "bfloat16", "enforce_eager": true, "gpu_memory_utilization": 0.85, "max_model_len": 4096}' \
EVAL_VLLM_LATENCY_OUT=$MDIR/VL_TP4_fid128.latency.json \
  nohup $PY tests/eval_8b_server_vllm.py 8811 > logs/m9/matrix_full/VL_TP4_fid128_server.log 2>&1 &
VLID=$!
if wait_ready logs/m9/matrix_full/VL_TP4_fid128_server.log $VLID; then
  $PY -m evalscope.cli.cli eval --model qwen3-8b-matrixVL-tp4 --api-url http://127.0.0.1:8811/v1 --api-key EMPTY \
    --datasets general_qa --dataset-args "$DARGS" \
    --generation-config '{"max_tokens": 128, "temperature": 0}' --limit 10 --eval-batch-size 1 \
    --timeout 900 --work-dir $PWD/workdir/matrix_VL_TP4_fid128 > logs/m9/matrix_full/VL_TP4_fid128.log 2>&1
  echo "VL-TP4 eval exit=$?"
else
  echo "VL-TP4 NOT READY"; tail -15 logs/m9/matrix_full/VL_TP4_fid128_server.log
fi
stop_server $VLID
echo TP4_PHASEA_DONE

