#!/bin/bash
set -u
# M11 L-graphfix-on — AUTO-GATED kick-off driver.
# Gate: TP=4 ladder campaign (TP4_LADDER_DONE + G1/G2/G3 checks per
# MILESTONE-M11-prod-adaptive-20261210.md). Then:
#   Arm A  production entry --tp 4, graph OFF   (new native-path TP=4 baseline)
#   Arm B  production entry --tp 4, --enable-graph  (the lever)
# Shared-arg contract: both arms byte-identical except --enable-graph.
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
ISO=/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix
export PYTHONPATH=$ISO
export LD_LIBRARY_PATH=$ISO/infinicore/lib:$ISO/infinilm/lib:/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export HCCL_SOCKET_IFNAME=eth0
export PYTHONUNBUFFERED=1
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
MDIR=$W/artifacts/m9/m11_graphfix_tp4_20261210
mkdir -p "$MDIR" "$W/logs/m9/m11_graphfix_tp4"
RES=$MDIR/results.jsonl
: > "$RES"
MODEL=/private/zenghua/Qwen3-8B
PORT=8821
LADLOG=$W/logs/m9/matrix_tp4_ladder_launcher.log

collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0
  local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
stop_server () { local TREE; TREE=$(collect_tree "$1")
  kill "$1" 2>/dev/null; sleep 5; kill -9 "$1" 2>/dev/null
  local c; for c in $TREE; do kill -9 "$c"; done; sleep 2
  pkill -9 -f 'VLLM::' 2>/dev/null; }

# ---- 1. WAIT for the ladder campaign ----
echo "M11 waiting for ladder campaign $(date +%H:%M:%S)"
for i in $(seq 1 120); do
  grep -q "TP4_LADDER_DONE" "$LADLOG" 2>/dev/null && break
  sleep 60
done
grep -q "TP4_LADDER_DONE" "$LADLOG" 2>/dev/null || { echo "M11_GATE_TIMEOUT ladder not done in 120min"; exit 1; }
echo "ladder campaign done $(date +%H:%M:%S)"

# ---- 2. GATE CHECK (G1 served, G2 CP parity, G3 gen256 datum) ----
$PY - "$W/artifacts/m9/matrix_tp4_ladder_20261210/matrix_tp4_ladder.jsonl" <<'PYEOF'
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
SW=("in2k_128","in2k_512","in4k_128","in4k_512")
served=[r for r in rows if r.get("leg") in ("BP","VL") and r.get("workload") in SW]
g1_ok=len(served)>=8 and all(r.get("gen_tokens")==(5120 if "512" in r["workload"] else 1280) for r in served)
cp=[r for r in rows if r.get("workload") in ("gen32","gen64","gen256")]
# latest row per cell wins: the log is append-only and carries superseded
# failure rows (gen256 rc=124 x2 on pre-iter-4 trees) alongside the retries
latest={}
for r in cp:
    latest[r.get("workload")]=r
g2_ok=len(latest)>=3 and all(r.get("bitwise_vs_eager") is True and r.get("votes_match") is True and r.get("sanity") is True for r in latest.values())
g3=latest.get("gen256")
g3_ok=g3 is not None and g3.get("decode_p50") is not None
g4=next((r for r in rows if r.get("leg")=="VL" and r.get("workload")=="in2k_128"),None)
print("GATE_SUMMARY:",json.dumps({"rows":len(rows),"served":len(served),"g1_ok":g1_ok,
      "cp_cells":len(cp),"g2_ok":g2_ok,"g3_ok":g3_ok,"g3_p50":g3 and g3.get("decode_p50"),
      "g4_vl_in2k128":g4 and g4.get("decode_p50")}))
sys.exit(0 if (g1_ok and g2_ok and g3_ok) else 1)
PYEOF
GATE_RC=$?
[ "$GATE_RC" -ne 0 ] && { echo "M11_GATE_FAILED rc=$GATE_RC — no M11 arms run"; exit 1; }
echo "gates passed $(date +%H:%M:%S)"

# ---- 3. preflight: clean GPUs or fail closed ----
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
if ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then
  echo "M11_GPU_BUSY"; ht-smi 2>/dev/null | tail -12; exit 1
fi

row_append () { # LABEL GRAPHFLAG PRC PLOG
  $PY - "$1" "$2" "$3" "$4" "$RES" "$MDIR" <<'PYEOF'
import json,sys,os,shutil,re
label,gf,prc,plog,res,mdir=sys.argv[1],sys.argv[2]=="1",int(sys.argv[3]),sys.argv[4],sys.argv[5],sys.argv[6]
val=None
m=re.search(r"##autohelix\["+re.escape(label)+r"_decode_ms_tok=([0-9.]+)\]",open(plog).read())
if m: val=float(m.group(1))
pj="/tmp/leg_probe_%s.json"%label
pjs=None
if os.path.exists(pj):
    shutil.copy(pj,os.path.join(mdir,os.path.basename(pj)))
    try: pjs=json.load(open(pj))
    except Exception: pjs=None
row={"arm":label,"enable_graph":gf,"runner_rc":prc,"decode_ms_tok_p50":val,
     "sanity_requests":(pjs or {}).get("request_count"),
     "sanity_gen_tokens":(pjs or {}).get("total_gen_tokens"),
     "sanity_errors":(pjs or {}).get("errors",(pjs or {}).get("error_count")),
     "probe_json":os.path.join(mdir,os.path.basename(pj)) if pjs else None,
     "note":"InfiniLM native production path, --tp 4, shared-arg A/B; client-side streaming accounting"}
open(res,"a").write(json.dumps(row)+"\n")
print("ROW:",json.dumps(row))
PYEOF
}

run_arm () { # LABEL GRAPHFLAG(0/1)
  local LABEL=$1 GF=$2; local GFLAG=""
  [ "$GF" = "1" ] && GFLAG="--enable-graph"
  echo "=== M11 arm $LABEL (enable_graph=$GF) $(date +%H:%M:%S) ==="
  pkill -9 -f inference_server.py 2>/dev/null; sleep 3
  local SLOG=$W/logs/m9/m11_graphfix_tp4/${LABEL}_server.log
  nohup $PY $ISO/infinilm/server/inference_server.py \
    --model $MODEL --device mars --tp 4 \
    --enable-paged-attn --block-size 256 --num-blocks 512 \
    --max-new-tokens 128 --ignore-eos \
    --host 127.0.0.1 --port $PORT $GFLAG \
    > "$SLOG" 2>&1 &
  local SPID=$! READY=0
  for i in $(seq 1 150); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { READY=1; break; }
    kill -0 "$SPID" 2>/dev/null || break; sleep 4
  done
  if [ "$READY" != "1" ]; then
    echo "M11_${LABEL}_NOT_READY"; tail -15 "$SLOG"
    echo "{\"arm\":\"$LABEL\",\"enable_graph\":$GF,\"server_not_ready\":true}" >> "$RES"
    stop_server "$SPID"; return
  fi
  echo "health ok"
  local PLOG=$W/logs/m9/m11_graphfix_tp4/${LABEL}_probe.log
  $PY "$W/tests/leg_stream_probe.py" --port $PORT --model qwen3-8b --leg "$LABEL" > "$PLOG" 2>&1
  local PRC=$?
  echo "arm $LABEL probe rc=$PRC"; tail -6 "$PLOG"
  stop_server "$SPID"; sleep 3
  row_append "$LABEL" "$GF" "$PRC" "$PLOG"
}

# ---- 4. the two arms ----
run_arm M11_BPprodTP4_graphoff 0
run_arm M11_BPprodTP4_graphon  1

pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null
echo; echo "M11_ARMS_DONE rows:"; wc -l "$RES"
cat "$RES"
