#!/bin/bash
set -u
# PHASE 2 鈥?INPUT-EXPANSION matrix: legs {BP,VL,CP} x prompt {~2k,~4k tok} x gen {128,512}, P=1.
# Waits for the phase-1 sweep (pid file arg $1) to finish, appends to the same matrix_full.jsonl.
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export M9_IC_GEMM=1
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export HCCL_SOCKET_IFNAME=eth0
export MODEL_DIR=/private/zenghua/Qwen3-8B
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
MDIR=$W/artifacts/m9/matrix_full_20261210
RES=$MDIR/matrix_full.jsonl

wait_ready () { local READY=0; for i in $(seq 1 200); do
  grep -q "ready in" "$1" 2>/dev/null && { READY=1; break; }
  kill -0 "$2" 2>/dev/null || break; sleep 4; done; [ "$READY" = "1" ]; }
collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0
  local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
stop_server () { local TREE; TREE=$(collect_tree "$1")
  kill "$1" 2>/dev/null; sleep 5; kill -9 "$1" 2>/dev/null
  local c; for c in $TREE; do kill -9 "$c" 2>/dev/null; done; sleep 2
  pkill -9 -f 'VLLM::' 2>/dev/null; }

run_cell () { # $1 LEG  $2 DS  $3 WN  $4 MAXTOK
  local LEG=$1 DATA=$2 WN=$3 MAXTOK=$4; local LIMIT=10
  case $LEG in
    BP) SRV=eval_8b_server_infinilm_paged.py; PORT=8812; MID=qwen3-8b-matrixBP-infinilm-paged; LENV=EVAL_INFINILM_PAGED_LATENCY_OUT;;
    VL) SRV=eval_8b_server_vllm.py;           PORT=8813; MID=qwen3-8b-matrixVL-vllm;           LENV=EVAL_VLLM_LATENCY_OUT;;
    CP) SRV=eval_8b_server_paged.py;          PORT=8807; MID=qwen3-8b-matrixCP-paged;          LENV=EVAL_PAGED_LATENCY_OUT;;
  esac
  local LAT=$MDIR/${LEG}_${WN}.latency.json
  local SLOG=$W/logs/m9/matrix_full/${LEG}_${WN}_server.log
  local ELOG=$W/logs/m9/matrix_full/${LEG}_${WN}.log
  echo "=== cell2 $LEG $WN (maxtok=$MAXTOK) start $(date +%H:%M:%S) ==="
  pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
  rm -f "$LAT"; cd "$W"
  env $LENV=$LAT nohup $PY "$W/tests/$SRV" $PORT "$W" > "$SLOG" 2>&1 &
  local SPID=$!
  if ! wait_ready "$SLOG" "$SPID"; then
    echo "{\"leg\":\"$LEG\",\"P\":1,\"workload\":\"$WN\",\"server_not_ready\":true}" >> $RES
    tail -20 "$SLOG"; stop_server "$SPID"; return
  fi
  curl -s http://127.0.0.1:$PORT/health >/dev/null
  local T0=$(date +%s)
  $PY -m evalscope.cli.cli eval \
    --model "$MID" --api-url http://127.0.0.1:$PORT/v1 --api-key EMPTY \
    --datasets general_qa \
    --dataset-args "{\"general_qa\": {\"local_path\": \"$DATA\", \"prompt_template\": \"{question}\\nAnswer directly with the final numeric value only (a single number), no explanation.\", \"metric_list\": [\"BLEU\", \"Rouge\"]}}" \
    --generation-config "{\"max_tokens\": $MAXTOK, \"temperature\": 0}" \
    --limit $LIMIT --eval-batch-size 1 --timeout 900 --work-dir "$W/workdir/matrix2_${LEG}_${WN}" \
    > "$ELOG" 2>&1
  local RC=$?; local T1=$(date +%s)
  echo "cell2 $LEG $WN exit=$RC wall=$((T1-T0))s"
  stop_server "$SPID"; sleep 3
  $PY - "$LEG" "$WN" "$MAXTOK" "$((T1-T0))" "$LAT" "$RES" <<'PYEOF'
import json,sys
leg,wn,maxtok,wall,lat,res = sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],sys.argv[6]
try:
    d=json.load(open(lat))
    row={"leg":leg,"P":1,"workload":wn,"limit":10,"max_tokens":maxtok,
         "evalscope_wall_s":wall,"requests":d.get("request_count"),
         "gen_tokens":d.get("total_gen_tokens"),
         "decode_p50":d.get("decode_ms_per_tok_p50"),
         "decode_p90":d.get("decode_ms_per_tok_p90"),
         "decode_mean":d.get("decode_ms_per_tok_mean"),
         "prefill_ms_tok_mean":d.get("prefill_ms_per_tok_mean"),
         "e2e_s":d.get("e2e_seconds_mean"),
         "sanity_tokens":d.get("total_gen_tokens")==10*maxtok}
except Exception as e:
    row={"leg":leg,"P":1,"workload":wn,"parse_error":str(e)}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
}

# wait for phase 1
while pgrep -f run_matrix_full_20261210.sh >/dev/null 2>&1; do sleep 60; done
echo "phase1 done, starting phase2 $(date +%H:%M:%S)"

D2=/private/zenghua/evaldata/gsm8k200-ctx2k
D4=/private/zenghua/evaldata/gsm8k200-ctx4k
for LEG in BP VL CP; do
  run_cell $LEG $D2 in2k_128 128
  run_cell $LEG $D2 in2k_512 512
  run_cell $LEG $D4 in4k_128 128
  run_cell $LEG $D4 in4k_512 512
done
pkill -9 -f eval_8b_server 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null
echo PHASE2_DONE rows:; wc -l $RES

