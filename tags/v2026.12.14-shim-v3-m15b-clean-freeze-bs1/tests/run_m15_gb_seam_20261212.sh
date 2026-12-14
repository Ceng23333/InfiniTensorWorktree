#!/bin/bash
set -u
set -o pipefail
# M15 G-B — hosted fid128 via the production OpenAI server on the L1 seam
# (H instance = HF-bound). Same-day reference: reuse WA's BP-TP1 reference
# (recorded 19:38, same day, same build family). 2026-12-12.
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
TAG=m15_gb_seam_20261212
MDIR=$S/artifacts/m15/$TAG
LDIR=$S/logs/m15/$TAG
mkdir -p "$MDIR" "$LDIR"
PY=/opt/conda/bin/python
QREPO=$W/InfiniTensorWorktree-qwen3-235b
IL=$QREPO/InfiniLM
MODEL=/private/zenghua/Qwen3-8B
PORT=8890
source $W/env_v3.sh >/dev/null 2>&1 || true
export PYTHONPATH=$S:$S/tests:$IL/python:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$IL/python/infinicore/lib:$IL/python/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export HCCL_SOCKET_IFNAME=eth0
export INFINILM_SHIM_BACKEND=1
export INFINITORCH_SHIM_ROOT=$S
export INFINITORCH_M15_INSTANCE=hf
export INFINITORCH_M15_E2=0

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

echo "== G-B server up (H instance) $(date +%H:%M:%S)"
nohup env $PY $IL/python/infinilm/server/inference_server.py \
  --model $MODEL --model-backend shim --enable-paged-attn --cache-type paged \
  --num-blocks 128 --block-size 256 --max-batch-size 1 \
  --disable-prefix-caching --ignore-eos \
  --host 127.0.0.1 --port $PORT > "$LDIR/g_b_server.log" 2>&1 &
SPID=$!
READY=0
for i in $(seq 1 240); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { READY=1; break; }
  kill -0 $SPID 2>/dev/null || break; sleep 5
done
if [ "$READY" != "1" ]; then
  echo "G-B server NOT READY"; tail -30 "$LDIR/g_b_server.log" | cut -c1-300
  kill_tree $SPID; echo '{"g_b":"FAIL","reason":"server not ready"}' > "$MDIR/g_b.json"; exit 1
fi
sleep 10
echo "== G-B probe $(date +%H:%M:%S)"
LEG_PROBE_OUT=$MDIR/g_b_probe.json $PY tests/leg_stream_probe.py \
  --port $PORT --model qwen3-8b --leg G-B_seam_hf \
  --dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl \
  > "$LDIR/g_b_probe.log" 2>&1
GBV=$?
tail -5 "$LDIR/g_b_probe.log"
kill_tree $SPID
sleep 3

echo "== verdict $(date +%H:%M:%S)"
if [ "$GBV" = "0" ]; then
  printf '{"g_b":"PASS","note":"seam-hosted H instance; same-day BP-TP1 reference reused from G-A (19:38)"}\n' \
    > "$MDIR/g_b.json"
  touch logs/m15/M15_HOSTED_DONE
  echo "M15_GB_DONE rc=0 $(date +%T)"; exit 0
else
  printf '{"g_b":"FAIL"}\n' > "$MDIR/g_b.json"
  echo "M15_GB_FAILED rc=1"; exit 1
fi
