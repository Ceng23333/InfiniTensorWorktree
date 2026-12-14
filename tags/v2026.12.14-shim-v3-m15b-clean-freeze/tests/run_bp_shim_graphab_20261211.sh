#!/bin/bash
set -u
# M11 follow-up: does the SHIM BP leg support the production config?
# A/B on the shim server (eval_8b_server_infinilm_paged.py + BP_ENABLE_GRAPH
# pass-through): fid128 cell with graph OFF (re-anchor vs 34.14) then ON.
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export MODEL_DIR=/private/zenghua/Qwen3-8B
export HCCL_SOCKET_IFNAME=eth0
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
MDIR=$W/artifacts/m9/m11_bp_shim_graphab_20261211
mkdir -p "$MDIR" "$W/logs/m9/m11_bp_shim_graphab"
RES=$MDIR/results.jsonl
: > "$RES"
DARGS='{"general_qa": {"local_path": "/private/zenghua/evaldata/gsm8k200", "prompt_template": "{question}\nAnswer directly with the final numeric value only (a single number), no explanation.", "metric_list": ["BLEU", "Rouge"]}}'

wait_ready () { local READY=0; for i in $(seq 1 120); do
  grep -q "ready in" "$1" 2>/dev/null && { READY=1; break; }
  kill -0 "$2" 2>/dev/null || break; sleep 5; done; [ "$READY" = "1" ]; }
collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0
  local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
stop_server () { local TREE; TREE=$(collect_tree "$1")
  kill "$1" 2>/dev/null; sleep 5; kill -9 "$1" 2>/dev/null
  local c; for c in $TREE; do kill -9 "$c"; done; sleep 2
  pkill -9 -f 'VLLM::' 2>/dev/null; }

run_cell () { # LABEL GRAPHFLAG
  local LABEL=$1 GF=$2
  echo "=== shim BP-TP4 fid128 $LABEL (BP_ENABLE_GRAPH=$GF) $(date +%H:%M:%S) ==="
  pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
  local LAT=$MDIR/BP_shim_${LABEL}.latency.json
  local SLOG=$W/logs/m9/m11_bp_shim_graphab/${LABEL}_server.log
  rm -f "$LAT"; cd "$W"
  env BP_TP=4 BP_DEVICE_IDS=0,1,2,3 BP_ENABLE_GRAPH=$GF \
    EVAL_INFINILM_PAGED_LATENCY_OUT=$LAT \
    nohup $PY tests/eval_8b_server_infinilm_paged.py 8812 > "$SLOG" 2>&1 &
  local SPID=$!
  if ! wait_ready "$SLOG" "$SPID"; then
    echo "SHIM_${LABEL}_NOT_READY"; tail -15 "$SLOG"
    echo "{\"cell\":\"$LABEL\",\"server_not_ready\":true}" >> "$RES"
    stop_server "$SPID"; return
  fi
  curl -s http://127.0.0.1:8812/health >/dev/null; echo "health ok"
  local T0=$(date +%s)
  $PY -m evalscope.cli.cli eval \
    --model qwen3-8b-matrixBP-tp4 --api-url http://127.0.0.1:8812/v1 --api-key EMPTY \
    --datasets general_qa --dataset-args "$DARGS" \
    --generation-config '{"max_tokens": 128, "temperature": 0}' \
    --limit 10 --eval-batch-size 1 --timeout 900 \
    --work-dir "$W/workdir/matrix_BP_shim_${LABEL}" \
    > "$W/logs/m9/m11_bp_shim_graphab/${LABEL}.log" 2>&1
  local RC=$?; local T1=$(date +%s)
  echo "shim $LABEL eval exit=$RC wall=$((T1-T0))s"
  stop_server "$SPID"; sleep 2
  $PY - "$LABEL" "$GF" "$((T1-T0))" "$LAT" "$RES" <<'PYEOF'
import json,sys
label,gf,wall,lat,res=sys.argv[1],sys.argv[2]=="1",int(sys.argv[3]),sys.argv[4],sys.argv[5]
try:
    d=json.load(open(lat))
    ea=d.get("engine_args",{})
    row={"cell":label,"enable_graph":gf,"leg":"BP","tp":4,"surface":"shim tests server",
         "workload":"fid128","limit":10,"evalscope_wall_s":wall,
         "requests":d.get("request_count"),"gen_tokens":d.get("total_gen_tokens"),
         "decode_p50":d.get("decode_ms_per_tok_p50"),"decode_p90":d.get("decode_ms_per_tok_p90"),
         "decode_mean":d.get("decode_ms_per_tok_mean"),"e2e_s":d.get("e2e_seconds_mean"),
         "engine_enable_graph_recorded":ea.get("enable_graph_compiling"),
         "sanity_tokens":d.get("total_gen_tokens")==10*128}
except Exception as e:
    row={"cell":label,"parse_error":str(e)}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
}

pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
if ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then
  echo "SHIM_AB_GPU_BUSY"; ht-smi 2>/dev/null | tail -12; exit 1
fi
run_cell graphoff 0
run_cell graphon  1
pkill -9 -f eval_8b_server 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null
echo; echo "SHIM_GRAPHAB_DONE rows:"; wc -l "$RES"
cat "$RES"
