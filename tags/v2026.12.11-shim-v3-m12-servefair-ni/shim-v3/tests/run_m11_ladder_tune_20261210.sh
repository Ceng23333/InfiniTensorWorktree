#!/bin/bash
set -u
# M11 L-ladder-tune sweep — env-only tuning of the InfiniLM graph bucket policy.
# PRECONDITIONS (checked, fail closed):
#   1. AOT ladder env patch applied to the hybrid-graphfix ISO tree
#      (patches/infinilm-aot-ladder-env-20261210.patch: INFINI_AOT_STEP_MAX /
#       INFINI_AOT_STEP_LADDER getters in infinilm/compile/env.py).
#   2. M11 A/B arms done: results.jsonl contains a passing graphon row.
# Grid (fid128 probe cells, graph ON everywhere — the lever arm config):
#   tune0_reanchor        (no overrides — reproducibility anchor of the A/B arm)
#   tune1_ladder_trim     INFINI_AOT_STEP_LADDER=512,1024,2048,4096
#   tune2_max2048         INFINI_AOT_STEP_MAX=2048
#   tune3_budget4096      INFINI_MAX_NUM_BATCHED_TOKENS=4096
#   tune4_budget4096_lp   INFINI_MAX_NUM_BATCHED_TOKENS=4096 INFINI_LONG_PREFILL_THRESHOLD=2048
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
ISO=/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix
export PYTHONPATH=$ISO
export LD_LIBRARY_PATH=$ISO/infinicore/lib:$ISO/infinilm/lib:/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export HCCL_SOCKET_IFNAME=eth0
export PYTHONUNBUFFERED=1
export INFINI_AOT_STEP_LADDER=""; export INFINI_AOT_STEP_MAX=""; export INFINI_LONG_PREFILL_THRESHOLD=""
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
MDIR=$W/artifacts/m9/m11_ladder_tune_20261210
mkdir -p "$MDIR" "$W/logs/m9/m11_ladder_tune"
RES=$MDIR/results.jsonl
: > "$RES"
MODEL=/private/zenghua/Qwen3-8B
PORT=8822

# ---- preconditions ----
grep -q "INFINI_AOT_STEP_MAX" "$ISO/infinilm/compile/env.py" 2>/dev/null \
  || { echo "LADDER_TUNE_PATCH_MISSING (apply patches/infinilm-aot-ladder-env-20261210.patch first)"; exit 1; }
$PY - "$W/artifacts/m9/m11_graphfix_tp4_20261210/results.jsonl" <<'PYEOF'
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ok=any(r.get("arm")=="M11_BPprodTP4_graphon" and r.get("decode_ms_tok_p50") for r in rows)
sys.exit(0 if ok else 1)
PYEOF
[ $? -ne 0 ] && { echo "LADDER_TUNE_AB_MISSING (run run_m11_graphfix_tp4_20261210.sh first)"; exit 1; }

collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0
  local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
stop_server () { local TREE; TREE=$(collect_tree "$1")
  kill "$1" 2>/dev/null; sleep 5; kill -9 "$1" 2>/dev/null
  local c; for c in $TREE; do kill -9 "$c"; done; sleep 2
  pkill -9 -f 'VLLM::' 2>/dev/null; }

run_cfg () { # LABEL EXTRA_ENV...
  local LABEL=$1; shift
  echo "=== tune cell $LABEL env: $* $(date +%H:%M:%S) ==="
  pkill -9 -f inference_server.py 2>/dev/null; sleep 3
  local SLOG=$W/logs/m9/m11_ladder_tune/${LABEL}_server.log
  env "$@" nohup $PY $ISO/infinilm/server/inference_server.py \
    --model $MODEL --device mars --tp 4 --enable-graph \
    --enable-paged-attn --block-size 256 --num-blocks 512 \
    --max-new-tokens 128 --ignore-eos \
    --host 127.0.0.1 --port $PORT > "$SLOG" 2>&1 &
  local SPID=$! READY=0
  for i in $(seq 1 150); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { READY=1; break; }
    kill -0 "$SPID" 2>/dev/null || break; sleep 4
  done
  if [ "$READY" != "1" ]; then
    echo "TUNE_${LABEL}_NOT_READY"; tail -12 "$SLOG"
    echo "{\"cell\":\"$LABEL\",\"server_not_ready\":true}" >> "$RES"
    stop_server "$SPID"; return
  fi
  local PLOG=$W/logs/m9/m11_ladder_tune/${LABEL}_probe.log
  $PY "$W/tests/leg_stream_probe.py" --port $PORT --model qwen3-8b --leg "TUNE_$LABEL" > "$PLOG" 2>&1
  local PRC=$?
  stop_server "$SPID"; sleep 3
  $PY - "$LABEL" "$PRC" "$PLOG" "$*" "$RES" <<'PYEOF'
import json,sys,re
label,prc,plog,envs,res=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4],sys.argv[5]
val=None
m=re.search(r"##autohelix\["+re.escape("TUNE_"+label)+r"_decode_ms_tok=([0-9.]+)\]",open(plog).read())
if m: val=float(m.group(1))
row={"cell":label,"enable_graph":True,"env":envs,"runner_rc":prc,"decode_ms_tok_p50":val,
     "note":"InfiniLM native path --tp 4 graph-on; bucket-ladder env sweep; fid128 probe accounting"}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
}

# ---- preflight ----
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
if ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then
  echo "LADDER_TUNE_GPU_BUSY"; ht-smi 2>/dev/null | tail -12; exit 1
fi

run_cfg tune0_reanchor
run_cfg tune1_ladder_trim INFINI_AOT_STEP_LADDER=512,1024,2048,4096
run_cfg tune2_max2048 INFINI_AOT_STEP_MAX=2048
run_cfg tune3_budget4096 INFINI_MAX_NUM_BATCHED_TOKENS=4096
run_cfg tune4_budget4096_lp INFINI_MAX_NUM_BATCHED_TOKENS=4096 INFINI_LONG_PREFILL_THRESHOLD=2048

pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null
echo; echo "M11_LADDER_TUNE_DONE rows:"; wc -l "$RES"
cat "$RES"
