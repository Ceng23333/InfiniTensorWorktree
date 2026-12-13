#!/bin/bash
set -u
set -o pipefail
# M15 G-R R2'-only rerun on the RESTORED (pre-exposure) runtime — per the
# G-R R-D bisect result: the hand-rebuilt _infinicore broke the native
# InferEngine ctor (ic->infinilm enum crossing); R1' PASS stands (recorded
# on the exposure runtime — captured_tp does not cross that boundary).
# R2' = the native production entry (cards 0-3, TP4 graph-on + tune4) on
# the restored runtime. Assembles g_r.json from R1' artifacts + this R2'.
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
TAG=m15_gr_r2_20261212
MDIR=$S/artifacts/m15/$TAG
LDIR=$S/logs/m15/$TAG
mkdir -p "$MDIR" "$LDIR"
PY=/opt/conda/bin/python
QREPO=$W/InfiniTensorWorktree-qwen3-235b
IL=$QREPO/InfiniLM
MODEL=/private/zenghua/Qwen3-8B
PORT=8892

collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0; local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
kill_tree () { local T; T=$(collect_tree "$1"); kill "$1" 2>/dev/null; sleep 3; kill -9 "$1" 2>/dev/null; for c in $T; do kill -9 "$c" 2>/dev/null; done; }

echo "== preflight $(date +%H:%M:%S)"
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null
sleep 5
BUSY=1
for i in $(seq 1 12); do
  if ! ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then BUSY=0; break; fi
  sleep 15
done
[ "$BUSY" = "0" ] || { echo "M15_GPU_BUSY"; ht-smi | tail -14; exit 1; }
echo "preflight clean"

source $W/env_v3.sh >/dev/null 2>&1 || true
export PYTHONPATH=$IL/python:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$IL/python/infinicore/lib:$IL/python/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export HCCL_SOCKET_IFNAME=eth0
export INFINI_MAX_NUM_BATCHED_TOKENS=4096
export INFINI_LONG_PREFILL_THRESHOLD=2048

echo "== R2' native server up (restored runtime) $(date +%H:%M:%S)"
nohup env $PY $IL/python/infinilm/server/inference_server.py \
  --model $MODEL --device mars --tp 4 --enable-paged-attn --enable-graph \
  --block-size 256 --num-blocks 512 --max-new-tokens 128 --ignore-eos \
  --host 127.0.0.1 --port $PORT > "$LDIR/r2_server.log" 2>&1 &
SPID=$!
READY=0
for i in $(seq 1 360); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { READY=1; break; }
  kill -0 $SPID 2>/dev/null || break; sleep 5
done
R2V=1
if [ "$READY" = "1" ]; then
  sleep 10
  LEG_PROBE_OUT=$MDIR/r2_probe.json $PY tests/leg_stream_probe.py \
    --port $PORT --model qwen3-8b --leg R2_native_m15 \
    --dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl \
    > "$LDIR/r2_probe.log" 2>&1
  tail -5 "$LDIR/r2_probe.log"
  if $PY tests/m15_r2_check.py "$MDIR/r2_probe.json" 2>&1 | tee "$LDIR/r2_check.log"; then R2V=0; fi
else
  echo "R2' server NOT READY"; tail -30 "$LDIR/r2_server.log" | cut -c1-300
fi
TREE=$(collect_tree $SPID); kill $SPID 2>/dev/null; sleep 5; kill -9 $SPID 2>/dev/null; for c in $TREE; do kill -9 "$c" 2>/dev/null; done
pkill -9 -f inference_server.py 2>/dev/null

# assemble g_r.json: R1' artifacts (earlier run) + this R2'
R1V=$($PY -c "import json; d=json.load(open('$S/artifacts/m15/m15_gr_20261212/r1_verdict.json')); print('PASS' if d.get('verdict')=='PASS' else 'FAIL')" 2>/dev/null || echo MISSING)
if [ "$R2V" = "0" ] && [ "$R1V" = "PASS" ]; then
  printf '{"g_r":"PASS","r1_fid128":"PASS (earlier run, exposure runtime — captured_tp does not cross the ic->infinilm boundary)","r2_native":"PASS (restored runtime)"}\n' \
    > "$MDIR/g_r.json"
  echo "M15_GR_DONE rc=0 $(date +%T)"; exit 0
else
  printf '{"g_r":"FAIL","r1_fid128":"%s","r2_native":"%s"}\n' \
    "$R1V" "$([ "$R2V" = 0 ] && echo PASS || echo FAIL)" > "$MDIR/g_r.json"
  echo "M15_GR_FAILED rc=1"; exit 1
fi
