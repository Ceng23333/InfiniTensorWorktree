#!/bin/bash
# M9 REQUEST-PARALLEL (P>1) legs — BP / VL / CP-B, run SEQUENTIALLY.
#   BP  — InfiniLM native PAGED engine (tests/eval_8b_server_infinilm_paged.py), port 8812
#   VL  — vendored mars vLLM offline engine (tests/eval_8b_server_vllm.py), port 8813
#   CPB — captured paged BATCHED variant (tests/eval_8b_server_paged_batched.py), port 8814
# For P in {4,8}: dispatch evalscope with concurrency P (evalscope 1.14.1 has
# NO --parallel flag; the concurrency knob is --eval-batch-size N = prediction
# ThreadPoolExecutor max_workers). Same dataset/limits as the P=1 fiducial:
# GSM8K-200 local, general_qa, LIMIT=10, max_tokens 128, temperature 0.
# ALWAYS pkill -9 -f eval_8b_server before a leg (stale-server GPU OOM lesson).
# Cards 0-3 only; never touch 4-7 (TP4 agent).
set -u
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native   # F-M9-8a fix — REQUIRED for BP
export HCCL_SOCKET_IFNAME=eth0
export MODEL_DIR=/private/zenghua/Qwen3-8B
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
DATA=/private/zenghua/evaldata/gsm8k200
DARGS='{"general_qa": {"local_path": "'$DATA'", "prompt_template": "{question}\nAnswer directly with the final numeric value only (a single number), no explanation.", "metric_list": ["BLEU", "Rouge"]}}'
GEN='{"max_tokens": 128, "temperature": 0}'
LIMIT=10
PS=${PS:-"4 8"}
LEGS=${LEGS:-"BP VL CPB"}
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

collect_tree () { # $1 pid -> print descendant pids (2+ levels; vLLM EngineCore spawns Workers)
  local KIDS
  KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0
  local k
  for k in $KIDS; do echo "$k"; collect_tree "$k"; done
}

stop_server () { # $1 pid
  # vLLM legs orphan VLLM::EngineCore / VLLM::Worker_TP* children that survive
  # the parent kill (F-M9-8d class recurrence — they pkill-match neither
  # eval_8b_server nor anything else and hold the GPU). Record the process
  # tree BEFORE killing the parent, then kill the recorded pids explicitly.
  local TREE
  TREE=$(collect_tree "$1")
  [ -n "$TREE" ] && echo "server children: $(echo $TREE | tr '\n' ' ')"
  kill "$1" 2>/dev/null
  sleep 5
  kill -9 "$1" 2>/dev/null
  local c
  for c in $TREE; do kill -9 "$c" 2>/dev/null; done
  sleep 2
  # belt-and-braces: no VLLM:: orphans may outlive a leg
  pkill -9 -f 'VLLM::' 2>/dev/null
}

run_evalscope () { # $1 model  $2 port  $3 workdir  $4 logfile  $5 P
  $PY -m evalscope.cli.cli eval \
    --model "$1" --api-url http://127.0.0.1:"$2"/v1 --api-key EMPTY \
    --datasets general_qa --dataset-args "$DARGS" \
    --generation-config "$GEN" --limit $LIMIT --eval-batch-size "$5" \
    --timeout 600 --work-dir "$3" \
    > "$4" 2>&1
  echo "evalscope exit=$?"
}

for P in $PS; do
for LEG in $LEGS; do
  case $LEG in
    BP)
      SRV=eval_8b_server_infinilm_paged.py; PORT=8812
      MODELID=qwen3-8b-legBP-infinilm-paged
      OUT=$W/artifacts/m9/es_bp_parallel_P$P.json
      EXTRA_ENV="EVAL_INFINILM_PAGED_LATENCY_OUT=$OUT"
      ;;
    VL)
      SRV=eval_8b_server_vllm.py; PORT=8813
      MODELID=qwen3-8b-legVL-vllm
      OUT=$W/artifacts/m9/es_vl_parallel_P$P.json
      EXTRA_ENV="EVAL_VLLM_LATENCY_OUT=$OUT"
      ;;
    CPB)
      SRV=eval_8b_server_paged_batched.py; PORT=8814
      MODELID=qwen3-8b-legCP-paged-batched
      OUT=$W/artifacts/m9/es_cp_parallel_P$P.json
      EXTRA_ENV="EVAL_PAGED_BATCHED_LATENCY_OUT=$OUT EVAL_PAGED_CONC=$P"
      ;;
    *) echo "unknown leg $LEG"; continue;;
  esac
  SLOG=logs/m9/p_par_${LEG}_P${P}_server.log
  ELOG=logs/m9/p_par_${LEG}_P${P}.log
  echo "=== P-parallel leg $LEG P=$P: $SRV port $PORT $(date +%H:%M:%S) ==="
  pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
  env $EXTRA_ENV nohup $PY $W/tests/$SRV $PORT $W > "$SLOG" 2>&1 &
  SPID=$!
  echo "$LEG server pid=$SPID"
  if wait_ready "$SLOG" $SPID; then
    curl -s http://127.0.0.1:$PORT/health; echo " <- health"
    T0=$(date +%s)
    run_evalscope "$MODELID" "$PORT" "$W/workdir/${LEG}_P${P}" "$ELOG" "$P"
    T1=$(date +%s)
    WALL=$((T1 - T0))
    echo "leg $LEG P=$P evalscope wall=${WALL}s"
    printf '{"leg": "%s", "P": %d, "evalscope_wall_s": %d, "limit": %d, "eval_batch_size": %d}\n' \
      "$LEG" "$P" "$WALL" "$LIMIT" "$P" > "$W/artifacts/m9/p_par_summary_${LEG}_P${P}.json"
    tail -3 "$ELOG" | head -3
  else
    echo "LEG_${LEG}_P${P}_SERVER_NOT_READY"; tail -30 "$SLOG"
    printf '{"leg": "%s", "P": %d, "server_not_ready": true}\n' "$LEG" "$P" \
      > "$W/artifacts/m9/p_par_summary_${LEG}_P${P}.json"
  fi
  stop_server $SPID
  ls -la "$OUT" 2>/dev/null
  tail -3 "$SLOG"
done
done
pkill -9 -f eval_8b_server 2>/dev/null
pkill -9 -f 'VLLM::' 2>/dev/null
echo P_PARALLEL_LEGS_DONE
