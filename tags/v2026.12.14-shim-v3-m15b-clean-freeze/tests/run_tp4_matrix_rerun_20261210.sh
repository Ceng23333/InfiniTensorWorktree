#!/bin/bash
set -u
# TP4 PERF-MATRIX RERUN — 3 legs x fiducial, 2026-12-10 evening. Non-destructive:
# fresh artifacts dir + *_rerun workdirs; morning reference (11:21-11:25) left untouched.
#   BP-TP4  InfiniLM native paged (eval_8b_server_infinilm_paged.py) :8810  cards 0-3
#   VL-TP4  vendored mars vLLM    (eval_8b_server_vllm.py)           :8811  cards 0-3
#   CP-TP4  captured harness      (tests/m9tp4_observe.sh)           cards 4-7
# Workload: gsm8k200 general_qa, LIMIT=10, max_tokens=128, temperature 0 (greedy), P=1.
# Morning reference: BP 33.7924 / VL 36.5372 decode p50; CP pre-fix harness 160.65
# (frozen lever tree 425aded7 now measures 22.06-22.74).
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export MODEL_DIR=/private/zenghua/Qwen3-8B
export HCCL_SOCKET_IFNAME=eth0
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
MDIR=$W/artifacts/m9/matrix_tp4_rerun_20261210
mkdir -p "$MDIR" "$W/logs/m9/matrix_tp4_rerun"
RES=$MDIR/matrix_tp4_rerun.jsonl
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

# ---- preflight: clean GPUs or fail closed ----
pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
pkill -9 -f 'tests/m9tp4_runner\.py' 2>/dev/null; sleep 2
if ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then
  echo "RERUN_GPU_BUSY"; ht-smi 2>/dev/null | tail -12; exit 1
fi
echo "preflight clean $(date +%H:%M:%S)"

# ---- cell 1: BP-TP4 fid128 ----
echo "=== BP-TP4 fid128 $(date +%H:%M:%S) ==="
pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
BP_TP=4 BP_DEVICE_IDS=0,1,2,3 EVAL_INFINILM_PAGED_LATENCY_OUT=$MDIR/BP_TP4_fid128.latency.json \
  nohup $PY tests/eval_8b_server_infinilm_paged.py 8810 > logs/m9/matrix_tp4_rerun/BP_TP4_fid128_server.log 2>&1 &
BPID=$!
if wait_ready logs/m9/matrix_tp4_rerun/BP_TP4_fid128_server.log $BPID; then
  curl -s http://127.0.0.1:8810/health >/dev/null; echo "BP health ok"
  T0=$(date +%s)
  $PY -m evalscope.cli.cli eval --model qwen3-8b-matrixBP-tp4 --api-url http://127.0.0.1:8810/v1 --api-key EMPTY \
    --datasets general_qa --dataset-args "$DARGS" \
    --generation-config '{"max_tokens": 128, "temperature": 0}' --limit 10 --eval-batch-size 1 \
    --timeout 900 --work-dir $PWD/workdir/matrix_BP_TP4_fid128_rerun > logs/m9/matrix_tp4_rerun/BP_TP4_fid128.log 2>&1
  echo "BP-TP4 eval exit=$?"
  T1=$(date +%s); BPWALL=$((T1-T0))
else
  echo "BP-TP4 NOT READY"; tail -15 logs/m9/matrix_tp4_rerun/BP_TP4_fid128_server.log
  echo "{\"leg\":\"BP\",\"tp\":4,\"workload\":\"fid128\",\"server_not_ready\":true}" >> $RES
  BPWALL=-1
fi
stop_server $BPID; sleep 2
if [ "$BPWALL" -ge 0 ]; then $PY - "BP" "$BPWALL" "$MDIR/BP_TP4_fid128.latency.json" "$RES" <<'PYEOF'
import json,sys
leg,wall,lat,res=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]
try:
    d=json.load(open(lat))
    row={"leg":leg,"tp":4,"workload":"fid128","limit":10,"max_tokens":128,"evalscope_wall_s":wall,
         "requests":d.get("request_count"),"gen_tokens":d.get("total_gen_tokens"),
         "decode_p50":d.get("decode_ms_per_tok_p50"),"decode_p90":d.get("decode_ms_per_tok_p90"),
         "decode_mean":d.get("decode_ms_per_tok_mean"),"e2e_s":d.get("e2e_seconds_mean"),
         "sanity_tokens":d.get("total_gen_tokens")==10*128}
except Exception as e:
    row={"leg":leg,"tp":4,"workload":"fid128","parse_error":str(e)}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
fi

# ---- cell 2: VL-TP4 fid128 ----
echo "=== VL-TP4 fid128 $(date +%H:%M:%S) ==="
pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
CUDA_VISIBLE_DEVICES=0,1,2,3 \
EVAL_VLLM_ARGS='{"tensor_parallel_size": 4, "dtype": "bfloat16", "enforce_eager": true, "gpu_memory_utilization": 0.85, "max_model_len": 4096}' \
EVAL_VLLM_LATENCY_OUT=$MDIR/VL_TP4_fid128.latency.json \
  nohup $PY tests/eval_8b_server_vllm.py 8811 > logs/m9/matrix_tp4_rerun/VL_TP4_fid128_server.log 2>&1 &
VLID=$!
if wait_ready logs/m9/matrix_tp4_rerun/VL_TP4_fid128_server.log $VLID; then
  curl -s http://127.0.0.1:8811/health >/dev/null; echo "VL health ok"
  T0=$(date +%s)
  $PY -m evalscope.cli.cli eval --model qwen3-8b-matrixVL-tp4 --api-url http://127.0.0.1:8811/v1 --api-key EMPTY \
    --datasets general_qa --dataset-args "$DARGS" \
    --generation-config '{"max_tokens": 128, "temperature": 0}' --limit 10 --eval-batch-size 1 \
    --timeout 900 --work-dir $PWD/workdir/matrix_VL_TP4_fid128_rerun > logs/m9/matrix_tp4_rerun/VL_TP4_fid128.log 2>&1
  echo "VL-TP4 eval exit=$?"
  T1=$(date +%s); VLWALL=$((T1-T0))
else
  echo "VL-TP4 NOT READY"; tail -15 logs/m9/matrix_tp4_rerun/VL_TP4_fid128_server.log
  echo "{\"leg\":\"VL\",\"tp\":4,\"workload\":\"fid128\",\"server_not_ready\":true}" >> $RES
  VLWALL=-1
fi
stop_server $VLID; sleep 2
if [ "$VLWALL" -ge 0 ]; then $PY - "VL" "$VLWALL" "$MDIR/VL_TP4_fid128.latency.json" "$RES" <<'PYEOF'
import json,sys
leg,wall,lat,res=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]
try:
    d=json.load(open(lat))
    row={"leg":leg,"tp":4,"workload":"fid128","limit":10,"max_tokens":128,"evalscope_wall_s":wall,
         "requests":d.get("request_count"),"gen_tokens":d.get("total_gen_tokens"),
         "decode_p50":d.get("decode_ms_per_tok_p50"),"decode_p90":d.get("decode_ms_per_tok_p90"),
         "decode_mean":d.get("decode_ms_per_tok_mean"),"e2e_s":d.get("e2e_seconds_mean"),
         "sanity_tokens":d.get("total_gen_tokens")==10*128}
except Exception as e:
    row={"leg":leg,"tp":4,"workload":"fid128","parse_error":str(e)}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
fi

# ---- cell 3: CP-TP4 captured harness (campaign observe, cards 4-7, fail-closed) ----
echo "=== CP-TP4 captured harness $(date +%H:%M:%S) ==="
pkill -9 -f 'tests/m9tp4_runner\.py' 2>/dev/null; sleep 2
bash tests/m9tp4_observe.sh > logs/m9/matrix_tp4_rerun/CP_TP4_harness.log 2>&1
CPRC=$?
echo "CP-TP4 observe rc=$CPRC"
if [ "$CPRC" -ne 0 ]; then
  tail -15 logs/m9/matrix_tp4_rerun/CP_TP4_harness.log
  echo "{\"leg\":\"CP\",\"tp\":4,\"workload\":\"fid128-harness\",\"observe_failed\":true,\"rc\":$CPRC}" >> $RES
else
  OBSJSON=$(grep '^diag_json=' logs/m9/matrix_tp4_rerun/CP_TP4_harness.log | head -1 | cut -d= -f2-)
  CPVAL=$(grep '^##autohelix' logs/m9/matrix_tp4_rerun/CP_TP4_harness.log | head -1 | sed 's/.*=//')
  $PY - "$OBSJSON" "$CPVAL" "$RES" <<'PYEOF'
import json,sys
obs,val,res=sys.argv[1],float(sys.argv[2]),sys.argv[3]
d=json.load(open(obs))
def p50(v):
    s=sorted(v); return s[len(s)//2] if s else None
row={"leg":"CP","tp":4,"workload":"fid128-harness","harness":"m9_tp4_captured_runner",
     "max_new":d.get("max_new"),"decode_p50":val,
     "eager_step_p50":p50((d.get("eager_step_ms") or [[None]])[0]),
     "bitwise_vs_eager":d.get("bitwise_vs_eager"),
     "votes_match":d.get("votes_match_across_ranks"),
     "first_divergence_vs_hf":d.get("first_divergence_vs_hf"),
     "captured_md5":(d.get("src",{}).get("md5",{}).get("vendored_vllm/m9_tp4_captured.py")),
     "obs_json":obs,
     "note":"harness p50 per-step decode wall rank0; NOT server-accounted"}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
fi

pkill -9 -f eval_8b_server 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null
echo; echo "TP4_MATRIX_RERUN_DONE rows:"; wc -l $RES
cat $RES
