#!/bin/bash
set -u
# FULL PERF MATRIX 鈥?three legs x concurrency x workload (2026-12-10, post-cp-resume promotion)
#   BP   InfiniLM native paged engine   (eval_8b_server_infinilm_paged.py) :8812
#   VL   vendored mars vLLM offline     (eval_8b_server_vllm.py)           :8813
#   CP   PROMOTED captured paged B=1    (eval_8b_server_paged.py)          :8807  P=1 only
#   CPB  captured paged batched interleave(eval_8b_server_paged_batched.py) :8814  P>1 only
# Workloads (gsm8k200 general_qa, temperature 0, greedy):
#   fid128  LIMIT=10  max_tokens=128  (fiducial 鈥?comparable to ALL prior legs)
#   gen512  LIMIT=10  max_tokens=512  (decode-scaling)
#   thr50   LIMIT=50  max_tokens=128  (sustained throughput window)
# Hygiene: tree-kill server stop (F-M9-19f VLLM:: orphans), takeover pkill per cell.
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export M9_IC_GEMM=1
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export HCCL_SOCKET_IFNAME=eth0
export MODEL_DIR=/private/zenghua/Qwen3-8B
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
DATA=/private/zenghua/evaldata/gsm8k200
MDIR=$W/artifacts/m9/matrix_full_20261210
mkdir -p "$MDIR" "$W/logs/m9/matrix_full"
RES=$MDIR/matrix_full.jsonl

wait_ready () { local READY=0; for i in $(seq 1 150); do
  grep -q "ready in" "$1" 2>/dev/null && { READY=1; break; }
  kill -0 "$2" 2>/dev/null || break; sleep 4; done; [ "$READY" = "1" ]; }

collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0
  local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }

stop_server () { local TREE; TREE=$(collect_tree "$1")
  kill "$1" 2>/dev/null; sleep 5; kill -9 "$1" 2>/dev/null
  local c; for c in $TREE; do kill -9 "$c" 2>/dev/null; done; sleep 2
  pkill -9 -f 'VLLM::' 2>/dev/null; }

run_cell () { # $1 LEG  $2 P  $3 WNAME  $4 LIMIT  $5 MAXTOK
  local LEG=$1 P=$2 WN=$3 LIMIT=$4 MAXTOK=$5
  case $LEG in
    BP)  SRV=eval_8b_server_infinilm_paged.py; PORT=8812; MID=qwen3-8b-matrixBP-infinilm-paged; LENV=EVAL_INFINILM_PAGED_LATENCY_OUT;;
    VL)  SRV=eval_8b_server_vllm.py;           PORT=8813; MID=qwen3-8b-matrixVL-vllm;           LENV=EVAL_VLLM_LATENCY_OUT;;
    CP)  SRV=eval_8b_server_paged.py;          PORT=8807; MID=qwen3-8b-matrixCP-paged;          LENV=EVAL_PAGED_LATENCY_OUT;;
    CPB) SRV=eval_8b_server_paged_batched.py;  PORT=8814; MID=qwen3-8b-matrixCPB-paged-batched; LENV=EVAL_PAGED_BATCHED_LATENCY_OUT;;
  esac
  local LAT=$MDIR/${LEG}_P${P}_${WN}.latency.json
  local SLOG=$W/logs/m9/matrix_full/${LEG}_P${P}_${WN}_server.log
  local ELOG=$W/logs/m9/matrix_full/${LEG}_P${P}_${WN}.log
  local EXTRA=""; [ "$LEG" = "CPB" ] && EXTRA="EVAL_PAGED_CONC=$P"
  echo "=== cell $LEG P=$P $WN (limit=$LIMIT maxtok=$MAXTOK) start $(date +%H:%M:%S) ==="
  pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
  rm -f "$LAT"
  cd "$W"
  env $LENV=$LAT $EXTRA nohup $PY "$W/tests/$SRV" $PORT "$W" > "$SLOG" 2>&1 &
  local SPID=$!
  if ! wait_ready "$SLOG" "$SPID"; then
    echo "{\"leg\":\"$LEG\",\"P\":$P,\"workload\":\"$WN\",\"server_not_ready\":true}" >> $RES
    echo "CELL_${LEG}_P${P}_${WN}_NOT_READY"; tail -20 "$SLOG"; stop_server "$SPID"; return
  fi
  curl -s http://127.0.0.1:$PORT/health >/dev/null; echo "health ok"
  local T0=$(date +%s)
  $PY -m evalscope.cli.cli eval \
    --model "$MID" --api-url http://127.0.0.1:$PORT/v1 --api-key EMPTY \
    --datasets general_qa \
    --dataset-args "{\"general_qa\": {\"local_path\": \"$DATA\", \"prompt_template\": \"{question}\\nAnswer directly with the final numeric value only (a single number), no explanation.\", \"metric_list\": [\"BLEU\", \"Rouge\"]}}" \
    --generation-config "{\"max_tokens\": $MAXTOK, \"temperature\": 0}" \
    --limit $LIMIT --eval-batch-size "$P" --timeout 900 --work-dir "$W/workdir/matrix_${LEG}_P${P}_${WN}" \
    > "$ELOG" 2>&1
  local RC=$?
  local T1=$(date +%s)
  echo "cell $LEG P=$P $WN evalscope exit=$RC wall=$((T1-T0))s"
  sleep 3
  $PY - "$LEG" "$P" "$WN" "$LIMIT" "$MAXTOK" "$((T1-T0))" "$LAT" "$RES" <<'PYEOF'
import json,sys
leg,P,wn,limit,maxtok,wall,lat,res = sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),sys.argv[7],sys.argv[8]
try:
    d=json.load(open(lat))
    row={"leg":leg,"P":P,"workload":wn,"limit":limit,"max_tokens":maxtok,
         "evalscope_wall_s":wall,
         "requests":d.get("request_count"),
         "gen_tokens":d.get("total_gen_tokens"),
         "decode_p50":d.get("decode_ms_per_tok_p50"),
         "decode_p90":d.get("decode_ms_per_tok_p90"),
         "decode_mean":d.get("decode_ms_per_tok_mean"),
         "e2e_s":d.get("e2e_seconds_mean")}
    row["sanity_tokens"] = (row["gen_tokens"]==limit*maxtok)
except Exception as e:
    row={"leg":leg,"P":P,"workload":wn,"parse_error":str(e)}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
  stop_server "$SPID"
}

# ---- matrix sweep ----
for WN_LIMIT_TOK in "fid128:10:128" "gen512:10:512" "thr50:50:128"; do
  WN=${WN_LIMIT_TOK%%:*}; REST=${WN_LIMIT_TOK#*:}; LIMIT=${REST%%:*}; MAXTOK=${REST##*:}
  for P in 1 4 8; do
    run_cell BP "$P" "$WN" "$LIMIT" "$MAXTOK"
    run_cell VL "$P" "$WN" "$LIMIT" "$MAXTOK"
    if [ "$P" = "1" ]; then run_cell CP 1 "$WN" "$LIMIT" "$MAXTOK"; else run_cell CPB "$P" "$WN" "$LIMIT" "$MAXTOK"; fi
  done
done
pkill -9 -f eval_8b_server 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null
echo; echo "MATRIX_FULL_DONE rows:"; wc -l $RES

