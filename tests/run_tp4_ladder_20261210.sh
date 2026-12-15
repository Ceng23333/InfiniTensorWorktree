#!/bin/bash
set -u
# TP4 I/O LADDER — legs x input x output, 2026-12-10 evening. Non-destructive:
# fresh artifacts dir artifacts/m9/matrix_tp4_ladder_20261210; fid128 rerun (19:54)
# and morning references untouched.
#   BP-TP4  InfiniLM native paged :8810  cards 0-3  EVAL_MAX_LEN=8192 (default 2048 would truncate 4k)
#   VL-TP4  vendored mars vLLM    :8811  cards 0-3  max_model_len 8192
#     cells: in2k_128 in2k_512 in4k_128 in4k_512  (gsm8k200-ctx2k / -ctx4k, LIMIT=10, greedy, P=1)
#   CP-TP4  captured harness      cards 4-7  (m9tp4_runner directly; gates identical to
#     m9tp4_observe.sh, parameterized). FROZEN-TREE CAP: MAXLEN=512 KV positions ->
#     prompt axis capped; cells = gen {32,64,256} at canonical 4-tok prompt + in300 probe.
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export MODEL_DIR=/private/zenghua/Qwen3-8B
export HCCL_SOCKET_IFNAME=eth0
export M9_IC_GEMM=1
export PYTHONUNBUFFERED=1
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
MDIR=$W/artifacts/m9/matrix_tp4_ladder_20261210
mkdir -p "$MDIR" "$W/logs/m9/matrix_tp4_ladder"
RES=$MDIR/matrix_tp4_ladder.jsonl
: > "$RES"
D2=/private/zenghua/evaldata/gsm8k200-ctx2k
D4=/private/zenghua/evaldata/gsm8k200-ctx4k

wait_ready () { local READY=0; for i in $(seq 1 120); do
  grep -q "ready in" "$1" 2>/dev/null && { READY=1; break; }
  kill -0 "$2" 2>/dev/null || break; sleep 5; done; [ "$READY" = "1" ]; }
collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0
  local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
stop_server () { local TREE; TREE=$(collect_tree "$1")
  kill "$1" 2>/dev/null; sleep 5; kill -9 "$1" 2>/dev/null
  local c; for c in $TREE; do kill -9 "$c"; done; sleep 2
  pkill -9 -f 'VLLM::' 2>/dev/null; }

# ---- preflight: clean GPUs or fail closed ----
pkill -9 -f eval_8b_server 2>/dev/null; pkill -9 -f 'tests/m9tp4_runner\.py' 2>/dev/null; sleep 3
if ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then
  echo "LADDER_GPU_BUSY"; ht-smi 2>/dev/null | tail -12; exit 1
fi
echo "preflight clean $(date +%H:%M:%S)"

served_row () { # leg wn wall lat
  $PY - "$1" "$2" "$3" "$4" "$RES" <<'PYEOF'
import json,sys
leg,wn,wall,lat,res=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5]
try:
    d=json.load(open(lat))
    mt=d.get("config_max_tokens") or 0
    row={"leg":leg,"tp":4,"workload":wn,"limit":10,"evalscope_wall_s":wall,
         "requests":d.get("request_count"),"gen_tokens":d.get("total_gen_tokens"),
         "decode_p50":d.get("decode_ms_per_tok_p50"),"decode_p90":d.get("decode_ms_per_tok_p90"),
         "decode_mean":d.get("decode_ms_per_tok_mean"),
         "prefill_ms_tok_mean":d.get("prefill_ms_per_tok_mean"),
         "e2e_s":d.get("e2e_seconds_mean")}
except Exception as e:
    row={"leg":leg,"tp":4,"workload":wn,"parse_error":str(e)}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
}

run_served () { # LEG SRV PORT MID LENV DSET WN MAXTOK EXTRA_ENV
  local LEG=$1 SRV=$2 PORT=$3 MID=$4 LENV=$5 DSET=$6 WN=$7 MAXTOK=$8; shift 8
  echo "=== $LEG $WN (maxtok=$MAXTOK) $(date +%H:%M:%S) ==="
  pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
  local LAT=$MDIR/${LEG}_TP4_${WN}.latency.json
  local SLOG=$W/logs/m9/matrix_tp4_ladder/${LEG}_TP4_${WN}_server.log
  rm -f "$LAT"; cd "$W"
  env "$LENV=$LAT" "$@" nohup $PY "tests/$SRV" "$PORT" > "$SLOG" 2>&1 &
  local SPID=$!
  if wait_ready "$SLOG" "$SPID"; then
    curl -s "http://127.0.0.1:$PORT/health" >/dev/null; echo "health ok"
    local T0=$(date +%s)
    $PY -m evalscope.cli.cli eval \
      --model "$MID" --api-url "http://127.0.0.1:$PORT/v1" --api-key EMPTY \
      --datasets general_qa \
      --dataset-args "{\"general_qa\": {\"local_path\": \"$DSET\", \"prompt_template\": \"{question}\\nAnswer directly with the final numeric value only (a single number), no explanation.\", \"metric_list\": [\"BLEU\", \"Rouge\"]}}" \
      --generation-config "{\"max_tokens\": $MAXTOK, \"temperature\": 0}" \
      --limit 10 --eval-batch-size 1 --timeout 1200 \
      --work-dir "$W/workdir/matrix_${LEG}_TP4_${WN}" \
      > "$W/logs/m9/matrix_tp4_ladder/${LEG}_TP4_${WN}.log" 2>&1
    local RC=$?; local T1=$(date +%s)
    echo "$LEG $WN eval exit=$RC wall=$((T1-T0))s"
    sleep 3; stop_server "$SPID"; sleep 2
    served_row "$LEG" "$WN" "$((T1-T0))" "$LAT"
  else
    echo "$LEG $WN NOT READY"; tail -12 "$SLOG"
    stop_server "$SPID"
    echo "{\"leg\":\"$LEG\",\"tp\":4,\"workload\":\"$WN\",\"server_not_ready\":true}" >> "$RES"
  fi
}

run_cp () { # WN MAXNEW [PROMPT]
  local WN=$1 MN=$2 PR="${3:-}"
  echo "=== CP-TP4 harness $WN (max_new=$MN) $(date +%H:%M:%S) ==="
  pkill -9 -f 'tests/m9tp4_runner\.py' 2>/dev/null; sleep 2
  local OUT=$MDIR/CP_TP4_${WN}.json LOG=$W/logs/m9/matrix_tp4_ladder/CP_TP4_${WN}.log
  cd "$W"
  if [ -n "$PR" ]; then
    timeout 1500 $PY tests/m9tp4_runner.py --model "$MODEL_DIR" --max-new "$MN" \
      --prompt "$PR" --json "$OUT" --label "ladder_${WN}" > "$LOG" 2>&1
  else
    timeout 1500 $PY tests/m9tp4_runner.py --model "$MODEL_DIR" --max-new "$MN" \
      --json "$OUT" --label "ladder_${WN}" > "$LOG" 2>&1
  fi
  local RC=$?
  echo "CP $WN runner rc=$RC"
  $PY - "$WN" "$MN" "$RC" "$OUT" "$LOG" "$RES" <<'PYEOF'
import json,sys,os
wn,mn,rc,out,log,res=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5],sys.argv[6]
def p50(v):
    s=sorted(v); return s[len(s)//2] if s else None
def fail(row):
    open(res,"a").write(json.dumps(row)+"\n"); print("ROW:",json.dumps(row))
if rc!=0 or not os.path.exists(out):
    fail({"leg":"CP","tp":4,"workload":wn,"max_new":mn,"runner_fail":True,"rc":rc}); sys.exit(0)
d=json.load(open(out))
steps=d.get("cap_step_ms") or [[],[],[],[]]
checks={"runner_ok":bool(d.get("ok")),"bitwise_vs_eager":d.get("bitwise_vs_eager") is True,
        "votes_match":d.get("votes_match_across_ranks") is True,
        "ntok":len(d.get("cap_tokens",[]))==mn,
        "steps":len(steps)==4 and all(len(s)==mn-1 for s in steps)}
row={"leg":"CP","tp":4,"workload":wn,"harness":"m9_tp4_captured_runner","max_new":mn,
     "prompt_tokens":len(d.get("prompt_ids",[])),
     "decode_p50":p50(steps[0]) if checks["steps"] else None,
     "eager_step_p50":p50((d.get("eager_step_ms") or [[None]])[0]),
     "bitwise_vs_eager":d.get("bitwise_vs_eager"),"votes_match":d.get("votes_match_across_ranks"),
     "first_divergence_vs_hf":d.get("first_divergence_vs_hf"),
     "captured_md5":d.get("src",{}).get("md5",{}).get("vendored_vllm/m9_tp4_captured.py"),
     "sanity":all(checks.values()),"checks":checks,
     "note":"harness p50 per-step decode wall rank0; NOT server-accounted; FROZEN-TREE CAP: MAXLEN=512 KV positions"}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
}

# ---- served I/O ladder: 4 cells x 2 legs ----
for CELL in "in2k_128:$D2:128" "in2k_512:$D2:512" "in4k_128:$D4:128" "in4k_512:$D4:512"; do
  WN=${CELL%%:*}; REST=${CELL#*:}; DSET=${REST%%:*}; MAXTOK=${REST##*:}
  run_served BP eval_8b_server_infinilm_paged.py 8810 qwen3-8b-matrixBP-tp4 \
    EVAL_INFINILM_PAGED_LATENCY_OUT "$DSET" "$WN" "$MAXTOK" \
    BP_TP=4 BP_DEVICE_IDS=0,1,2,3 EVAL_MAX_LEN=8192
  run_served VL eval_8b_server_vllm.py 8811 qwen3-8b-matrixVL-tp4 \
    EVAL_VLLM_LATENCY_OUT "$DSET" "$WN" "$MAXTOK" \
    CUDA_VISIBLE_DEVICES=0,1,2,3 \
    EVAL_VLLM_ARGS='{"tensor_parallel_size": 4, "dtype": "bfloat16", "enforce_eager": true, "gpu_memory_utilization": 0.85, "max_model_len": 8192}'
done

# ---- CP-TP4 harness: output ladder + prompt probe (frozen-tree cap documented) ----
run_cp gen32 32
run_cp gen64 64
run_cp gen256 256
CPProbe=$($PY - "$D2" <<'PYEOF'
import json,sys
line=open(sys.argv[1]+"/default_test.jsonl").readline()
d=json.loads(line)
q=d.get("question") or next(v for v in d.values() if isinstance(v,str) and len(v)>200)
open("/tmp/cp_probe_prompt.txt","w").write(q[:1300])
PYEOF
) && run_cp in300_gen32 32 "$(cat /tmp/cp_probe_prompt.txt)"

pkill -9 -f eval_8b_server 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null; pkill -9 -f 'tests/m9tp4_runner\.py' 2>/dev/null
echo; echo "TP4_LADDER_DONE rows:"; wc -l $RES
cat $RES
