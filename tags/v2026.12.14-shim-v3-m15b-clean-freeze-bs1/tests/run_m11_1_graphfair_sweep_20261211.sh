#!/bin/bash
set -u
# M11.1 FAIR SWEEP (work items 3 + BP/VL half of 5) -- Section-A I/O ladder with the
# productive (GRAPH-ENABLED) config on both served legs. cards 0-3. 2026-12-11.
#
#   BP-TP4  shim InfiniLM native paged :8810  BP_ENABLE_GRAPH=1
#           (pass-through md5 9783cf89..., default 0 = shipped behaviour)
#   VL-TP4  vendored mars vLLM        :8811  EVAL_VLLM_ARGS enforce_eager:false
#           (ladder/rerun drivers ran enforce_eager:true -> every prior VL matrix
#            number is EAGER; F-M9-25)
#
# Cells: fid128 (gsm8k200 x 128) + in2k/in4k x 128/512 (gsm8k200-ctx2k / -ctx4k);
#        LIMIT=10, greedy, P=1. Uniform per-leg window config across all 5 cells
#        (BP EVAL_MAX_LEN=8192, VL max_model_len 8192).
# Non-destructive: fresh artifacts dir; eager references stay untouched.
# Modelled verbatim on run_tp4_ladder_20261210.sh run_served (same env knobs, ports,
# evalscope args, fail-closed GPU preflight, tree-kill server hygiene).
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export MODEL_DIR=/private/zenghua/Qwen3-8B
export HCCL_SOCKET_IFNAME=eth0
export PYTHONUNBUFFERED=1
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
TAG=m11_1_graphfair_sweep_20261211
MDIR=$W/artifacts/m9/$TAG
LDIR=$W/logs/m9/$TAG
mkdir -p "$MDIR" "$LDIR"
RES=$MDIR/graphfair_sweep.jsonl
: > "$RES"
D0=/private/zenghua/evaldata/gsm8k200
D2=/private/zenghua/evaldata/gsm8k200-ctx2k
D4=/private/zenghua/evaldata/gsm8k200-ctx4k
TPL='{question}\nAnswer directly with the final numeric value only (a single number), no explanation.'
# work item 3: the ONE fairness flip (was "enforce_eager": true)
VLARGS='{"tensor_parallel_size": 4, "dtype": "bfloat16", "enforce_eager": false, "gpu_memory_utilization": 0.85, "max_model_len": 8192}'

wait_ready () { local READY=0; for i in $(seq 1 240); do
  grep -q "ready in" "$1" 2>/dev/null && { READY=1; break; }
  kill -0 "$2" 2>/dev/null || break; sleep 5; done; [ "$READY" = "1" ]; }
collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0
  local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
stop_server () { local TREE; TREE=$(collect_tree "$1")
  kill "$1" 2>/dev/null; sleep 5; kill -9 "$1" 2>/dev/null
  local c; for c in $TREE; do kill -9 "$c"; done; sleep 2
  pkill -9 -f 'VLLM::' 2>/dev/null; }

# ---- preflight: clean GPUs or fail closed ----
pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
if ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then
  echo "SWEEP_GPU_BUSY"; ht-smi 2>/dev/null | tail -12; exit 1
fi
echo "preflight clean $(date +%H:%M:%S)"

row () { # LEG WN MAXTOK RC WALL SLOG LAT RES
  $PY - "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" <<'PYEOF'
import json,sys,re
leg,wn,mtok,rc,wall,slog,lat,res=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6],sys.argv[7],sys.argv[8]
try:
    d=json.load(open(lat))
    ev=0
    try:
        ev=sum(1 for l in open(slog,errors="replace") if re.search(r"captur|cudagraph|cuda graph|graph.{0,12}mode|compil",l,re.I))
    except OSError: pass
    m=re.search(r"ready in (\d+)s",open(slog,errors="replace").read())
    cfg=(d.get("vllm_args") or {})
    row={"leg":leg,"tp":4,"graph":True,"workload":wn,"max_tokens":mtok,"limit":10,
         "surface":("shim InfiniLM native paged + BP_ENABLE_GRAPH=1" if leg=="BP" else "vendored mars vLLM offline + enforce_eager=false"),
         "evalscope_rc":rc,"evalscope_wall_s":wall,"ready_s":int(m.group(1)) if m else None,
         "requests":d.get("request_count"),"gen_tokens":d.get("total_gen_tokens"),
         "decode_p50":d.get("decode_ms_per_tok_p50"),"decode_p90":d.get("decode_ms_per_tok_p90"),
         "decode_mean":d.get("decode_ms_per_tok_mean"),
         "prefill_ms_tok_mean":d.get("prefill_ms_per_tok_mean"),
         "prompt_tok_total":d.get("prefill_prompt_tokens_total"),
         "e2e_s":d.get("e2e_seconds_mean"),"errors":d.get("errors",0),
         "engine_enable_graph_recorded":(d.get("engine_args") or {}).get("enable_graph_compiling"),
         "vllm_enforce_eager":cfg.get("enforce_eager"),"vllm_max_model_len":cfg.get("max_model_len"),
         "graph_log_lines":ev,
         "sanity_tokens":d.get("total_gen_tokens")==10*mtok,"sanity_requests":d.get("request_count")==10,
         "sanity_rc":rc==0}
    row["sanity"]=bool(row["sanity_tokens"] and row["sanity_requests"] and row["sanity_rc"] and not d.get("errors"))
except Exception as e:
    row={"leg":leg,"tp":4,"graph":True,"workload":wn,"max_tokens":mtok,"parse_error":str(e),"sanity":False}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
}

VL_SKIP=0
run_served () { # LEG SRV PORT MID LENV DSET WN MAXTOK EXTRA_ENV...
  local LEG=$1 SRV=$2 PORT=$3 MID=$4 LENV=$5 DSET=$6 WN=$7 MAXTOK=$8; shift 8
  if [ "$LEG" = "VL" ] && [ "$VL_SKIP" = "1" ]; then
    echo "{\"leg\":\"VL\",\"tp\":4,\"graph\":true,\"workload\":\"$WN\",\"skipped\":true,\"reason\":\"VL fid128 not ready with enforce_eager=false\"}" >> "$RES"
    echo "=== VL $WN SKIPPED (VL fid128 not ready) ==="; return
  fi
  echo "=== $LEG-TP4 GRAPH-ON $WN (maxtok=$MAXTOK) $(date +%H:%M:%S) ==="
  pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
  local LAT=$MDIR/${LEG}_TP4_${WN}.latency.json
  local SLOG=$LDIR/${LEG}_TP4_${WN}_server.log
  rm -f "$LAT"; cd "$W"
  env "$LENV=$LAT" "$@" nohup $PY "tests/$SRV" "$PORT" > "$SLOG" 2>&1 &
  local SPID=$!
  if wait_ready "$SLOG" "$SPID"; then
    curl -s "http://127.0.0.1:$PORT/health" >/dev/null; echo "health ok"
    local T0=$(date +%s)
    $PY -m evalscope.cli.cli eval \
      --model "$MID" --api-url "http://127.0.0.1:$PORT/v1" --api-key EMPTY \
      --datasets general_qa \
      --dataset-args "{\"general_qa\": {\"local_path\": \"$DSET\", \"prompt_template\": \"$TPL\", \"metric_list\": [\"BLEU\", \"Rouge\"]}}" \
      --generation-config "{\"max_tokens\": $MAXTOK, \"temperature\": 0}" \
      --limit 10 --eval-batch-size 1 --timeout 1200 \
      --work-dir "$W/workdir/m11_1_${LEG}graph_TP4_${WN}" \
      > "$LDIR/${LEG}_TP4_${WN}.log" 2>&1
    local RC=$?; local T1=$(date +%s)
    echo "$LEG $WN eval exit=$RC wall=$((T1-T0))s"
    sleep 3; stop_server "$SPID"; sleep 2
    row "$LEG" "$WN" "$MAXTOK" "$RC" "$((T1-T0))" "$SLOG" "$LAT" "$RES"
  else
    echo "$LEG $WN NOT READY"; tail -25 "$SLOG"
    stop_server "$SPID"
    echo "{\"leg\":\"$LEG\",\"tp\":4,\"graph\":true,\"workload\":\"$WN\",\"server_not_ready\":true,\"sanity\":false}" >> "$RES"
    if [ "$LEG" = "VL" ] && [ "$WN" = "fid128" ]; then VL_SKIP=1; fi
  fi
}

BPENV=(BP_TP=4 BP_DEVICE_IDS=0,1,2,3 BP_ENABLE_GRAPH=1 EVAL_MAX_LEN=8192)
VLENV=(CUDA_VISIBLE_DEVICES=0,1,2,3 "EVAL_VLLM_ARGS=$VLARGS")

# ---- fiducial cell first (fast verdict on the VL graph flip) ----
run_served BP eval_8b_server_infinilm_paged.py 8810 qwen3-8b-matrixBP-tp4 \
  EVAL_INFINILM_PAGED_LATENCY_OUT "$D0" fid128 128 "${BPENV[@]}"
run_served VL eval_8b_server_vllm.py 8811 qwen3-8b-matrixVL-tp4 \
  EVAL_VLLM_LATENCY_OUT "$D0" fid128 128 "${VLENV[@]}"

# ---- served I/O ladder: 4 cells x 2 legs (same order as the eager ladder) ----
for CELL in "in2k_128:$D2:128" "in2k_512:$D2:512" "in4k_128:$D4:128" "in4k_512:$D4:512"; do
  WN=${CELL%%:*}; REST=${CELL#*:}; DSET=${REST%%:*}; MAXTOK=${REST##*:}
  run_served BP eval_8b_server_infinilm_paged.py 8810 qwen3-8b-matrixBP-tp4 \
    EVAL_INFINILM_PAGED_LATENCY_OUT "$DSET" "$WN" "$MAXTOK" "${BPENV[@]}"
  run_served VL eval_8b_server_vllm.py 8811 qwen3-8b-matrixVL-tp4 \
    EVAL_VLLM_LATENCY_OUT "$DSET" "$WN" "$MAXTOK" "${VLENV[@]}"
done

pkill -9 -f eval_8b_server 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null
echo; echo "M11_1_GRAPHFAIR_SWEEP_DONE rows:"; wc -l "$RES"
cat "$RES"
