#!/bin/bash
set -u
set -o pipefail
# native-paged-TP4 observe driver (campaign shim-profile-8b, baseline family
# per operator direction 2026-12-12: the NATIVE InfiniLM paged TP4 production
# path is the baseline; the shim leg's stop rule is judged against it).
# Exact M15 G-R R2' recipe: native production entry, cards 0-3, TP4,
# paged, graphs-ON + tune4 envs, restored (pre-exposure) runtime.
# Emits ##autohelix[native_paged_tp4_decode_ms_tok=<p50>] + diag lines.
# Client-side family ONLY (same leg_stream_probe workload as the shim leg).
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
QREPO=$W/InfiniTensorWorktree-qwen3-235b
IL=$QREPO/InfiniLM
MODEL=/private/zenghua/Qwen3-8B
PORT=${PORT:-8893}
WLOGDIR=$S/logs/shimprof
mkdir -p "$WLOGDIR"
TAG=$(date +%Y%m%d%H%M%S)
SLOG=$WLOGDIR/native_tp4_server_$TAG.log
PLOG=$WLOGDIR/native_tp4_probe_$TAG.json

collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0; local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
kill_tree () { local T; T=$(collect_tree "$1"); kill "$1" 2>/dev/null; sleep 3; kill -9 "$1" 2>/dev/null; for c in $T; do kill -9 "$c"; done; }

echo "== preflight $(date +%H:%M:%S)"
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null
sleep 5
BUSY=1
for i in $(seq 1 12); do
  if ! ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then BUSY=0; break; fi
  sleep 15
done
[ "$BUSY" = "0" ] || { echo "NATIVE_TP4_GPU_BUSY"; ht-smi | tail -14; exit 1; }
echo "preflight clean"

source $W/env_v3.sh >/dev/null 2>&1 || true
export PYTHONPATH=$IL/python:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$IL/python/infinicore/lib:$IL/python/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export HCCL_SOCKET_IFNAME=eth0
export INFINI_MAX_NUM_BATCHED_TOKENS=4096
export INFINI_LONG_PREFILL_THRESHOLD=2048

echo "== native TP4 server up $(date +%H:%M:%S)"
nohup env $PY $IL/python/infinilm/server/inference_server.py \
  --model $MODEL --device mars --tp 4 --enable-paged-attn --enable-graph \
  --block-size 256 --num-blocks 512 --max-new-tokens 128 --ignore-eos \
  --host 127.0.0.1 --port $PORT > "$SLOG" 2>&1 &
SPID=$!
READY=0
for i in $(seq 1 360); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { READY=1; break; }
  kill -0 $SPID 2>/dev/null || break; sleep 5
done
if [ "$READY" != "1" ]; then
  echo "NATIVE_TP4_SERVER_NOT_READY"; tail -30 "$SLOG" | cut -c1-300
  kill_tree $SPID; exit 1
fi
sleep 10

echo "== probe $(date +%H:%M:%S)"
LEG_PROBE_OUT=$PLOG /opt/conda/bin/python $S/tests/leg_stream_probe.py \
  --port $PORT --model qwen3-8b --leg native_paged_tp4 \
  --dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl
RC=$?
kill_tree $SPID
sleep 3
pkill -9 -f inference_server.py 2>/dev/null
[ "$RC" = "0" ] || { echo "NATIVE_TP4_PROBE_FAIL rc=$RC"; exit 1; }
/opt/conda/bin/python - "$PLOG" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
rows = d.get("rows", [])
dec = sorted(x["decode_ms_per_tok"] for x in rows if "error" not in x)
p90 = dec[min(len(dec)-1, int(round(0.9*(len(dec)-1))))] if dec else None
print(f"diag_decode_p90_ms={p90:.4f}" if p90 else "diag_decode_p90_ms=NA")
print("diag_tp=4")
print("diag_graph=1")
PYEOF
echo "NATIVE_TP4_OBSERVE_DONE rc=0 $(date +%T)"
exit 0
