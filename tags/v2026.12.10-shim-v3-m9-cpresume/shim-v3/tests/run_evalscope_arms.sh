#!/bin/bash
# M9 evalscope legs BP + VL, run SEQUENTIALLY (GPU 0 shared, ic context thread-local).
#   BP — InfiniLM native PAGED engine (tests/eval_8b_server_infinilm_paged.py), port 8808
#   VL — vendored mars vLLM offline engine (tests/eval_8b_server_vllm.py), port 8809
# Mirrors run_evalscope_paged.sh (leg CP): GSM8K-200 local dataset, general_qa,
# LIMIT=10, max_tokens 128, temperature 0. ALWAYS pkill -9 -f eval_8b_server
# before a leg (stale-server GPU OOM lesson from the CP run).
set -u
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export INFINILM_MARS_GEMM_BACKEND=infiniops MODEL_DIR=/private/zenghua/Qwen3-8B
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
DATA=/private/zenghua/evaldata/gsm8k200
DARGS='{"general_qa": {"local_path": "'$DATA'", "prompt_template": "{question}\nAnswer directly with the final numeric value only (a single number), no explanation.", "metric_list": ["BLEU", "Rouge"]}}'
GEN='{"max_tokens": 128, "temperature": 0}'
LIMIT=10
RUN_LEGS=${RUN_LEGS:-BP,VL}     # comma list; RUN_LEGS=VL skips the BP leg
mkdir -p logs/m9 artifacts/m9

wait_ready () { # $1 log  $2 pid
  local READY=0
  for i in $(seq 1 150); do   # 150 x 4s = 10 min
    if grep -q "ready in" "$1" 2>/dev/null; then READY=1; break; fi
    kill -0 "$2" 2>/dev/null || break
    sleep 4
  done
  [ "$READY" = "1" ]
}

stop_server () { # $1 pid
  kill "$1" 2>/dev/null
  sleep 5
  kill -9 "$1" 2>/dev/null
  sleep 2
}

run_evalscope () { # $1 model  $2 port  $3 workdir  $4 logfile
  $PY -m evalscope.cli.cli eval \
    --model "$1" --api-url http://127.0.0.1:"$2"/v1 --api-key EMPTY \
    --datasets general_qa --dataset-args "$DARGS" \
    --generation-config "$GEN" --limit $LIMIT --work-dir "$3" \
    > "$4" 2>&1
  echo "evalscope exit=$?"
}

# ---------------------------------------------------------------- leg BP ----
if [[ ",$RUN_LEGS," == *",BP,"* ]]; then
echo "=== leg BP: InfiniLM native PAGED engine $(date +%H:%M:%S) ==="
pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
EVAL_INFINILM_PAGED_LATENCY_OUT=$W/artifacts/m9/es_infinilm_paged_latency.json \
  nohup $PY $W/tests/eval_8b_server_infinilm_paged.py 8808 $W > logs/m9/es_legBP_server.log 2>&1 &
BPID=$!
echo "BP server pid=$BPID"
if wait_ready logs/m9/es_legBP_server.log $BPID; then
  curl -s http://127.0.0.1:8808/health; echo " <- health"
  run_evalscope qwen3-8b-legBP-infinilm-paged 8808 $W/workdir/evalscope_legBP logs/m9/es_legBP.log
  echo "leg BP exit done"
else
  echo "LEG_BP_SERVER_NOT_READY"; tail -30 logs/m9/es_legBP_server.log
fi
stop_server $BPID
ls -la $W/artifacts/m9/es_infinilm_paged_latency.json 2>/dev/null
tail -3 logs/m9/es_legBP_server.log
fi

# ---------------------------------------------------------------- leg VL ----
if [[ ",$RUN_LEGS," == *",VL,"* ]]; then
echo "=== leg VL: vendored mars vLLM offline engine $(date +%H:%M:%S) ==="
pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
EVAL_VLLM_LATENCY_OUT=$W/artifacts/m9/es_vllm_latency.json \
  nohup $PY $W/tests/eval_8b_server_vllm.py 8809 $W > logs/m9/es_legVL_server.log 2>&1 &
VLID=$!
echo "VL server pid=$VLID"
if wait_ready logs/m9/es_legVL_server.log $VLID; then
  curl -s http://127.0.0.1:8809/health; echo " <- health"
  run_evalscope qwen3-8b-legVL-vllm 8809 $W/workdir/evalscope_legVL logs/m9/es_legVL.log
  echo "leg VL exit done"
else
  echo "LEG_VL_SERVER_NOT_READY"; tail -30 logs/m9/es_legVL_server.log
fi
stop_server $VLID
ls -la $W/artifacts/m9/es_vllm_latency.json 2>/dev/null
tail -3 logs/m9/es_legVL_server.log
fi

echo EVALSCOPE_LEGS_BP_VL_DONE
