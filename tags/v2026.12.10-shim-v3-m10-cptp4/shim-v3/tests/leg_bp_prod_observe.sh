#!/usr/bin/env bash
# BP-PROD leg observe — InfiniLM PRODUCTION entry (inference_server.py,
# hybrid-graphfix isolated worktree: FastAPI + AsyncLLMEngine in-process)
# under the fiducial streaming workload. Follows the m9cp observe driver
# discipline: takeover pkill (script-file form, F-M9-8d) -> start server
# (LEG_TRACE=1 wraps it in hcTracer -t api,stream) -> /health poll ->
# tests/leg_stream_probe.py (10 sequential streaming requests, 128 tok,
# client-side decode accounting) -> TERM+KILL tree -> emit
# ##autohelix[BPprod_decode_ms_tok=<p50>] + diag_* lines.
#
# Defaults = production behavior: paged cache ON (explicit), graph capture
# OFF (server default), eager attention — the shipped stack, not a tuned arm.
set -u
ISO=/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix
PY=/opt/conda/bin/python
MODEL=/private/zenghua/Qwen3-8B
PORT=8821
LEG=BPprod
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
SLOG=$W/logs/m9/leg_bp_prod_server.log
PLOG=$W/logs/m9/leg_bp_prod_probe.log
mkdir -p "$W/logs/m9" "$W/tracer_out_cp"

export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=$ISO/infinicore/lib:$ISO/infinilm/lib:/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib
export PYTHONPATH=$ISO
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native   # F-M9-8a, required for BP paged
export HCCL_SOCKET_IFNAME=eth0
export PYTHONUNBUFFERED=1
export LEG_PROBE_OUT=/tmp/leg_probe_$LEG.json

collect_tree () {
  local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0
  local k
  for k in $KIDS; do echo "$k"; collect_tree "$k"; done
}

stop_server () {
  local TREE; TREE=$(collect_tree "$1")
  kill "$1" 2>/dev/null; sleep 5; kill -9 "$1" 2>/dev/null
  local c
  for c in $TREE; do kill -9 "$c" 2>/dev/null; done
  sleep 2
}

# ---- takeover discipline -------------------------------------------------
pkill -9 -f eval_8b_server 2>/dev/null; sleep 2
pkill -9 -f "inference_server.py" 2>/dev/null; sleep 3

# ---- start the production server (optionally tracer-wrapped) -------------
if [ "${LEG_TRACE:-0}" = "1" ]; then
  HCTRACER_BIN=/opt/hpcc-3.9.0/bin/hcTracer
  TRDIR=$W/tracer_out_cp/leg_${LEG}_$(date +%Y%m%d%H%M%S)
  mkdir -p "$TRDIR"
  ( cd "$TRDIR" && \
    nohup "$HCTRACER_BIN" -t api,stream --odname raw --name leg_$LEG \
      "$PY" $ISO/infinilm/server/inference_server.py \
      --model $MODEL --device mars --tp 1 \
      --enable-paged-attn --block-size 256 --num-blocks 512 \
      --max-new-tokens 128 --ignore-eos \
      --host 127.0.0.1 --port $PORT \
      > "$SLOG" 2>&1 & echo $! > "$TRDIR/server.pid" )
  SPID=$(cat "$TRDIR/server.pid")
  echo "trace dir: $TRDIR"
else
  nohup "$PY" $ISO/infinilm/server/inference_server.py \
      --model $MODEL --device mars --tp 1 \
      --enable-paged-attn --block-size 256 --num-blocks 512 \
      --max-new-tokens 128 --ignore-eos \
      --host 127.0.0.1 --port $PORT \
      > "$SLOG" 2>&1 &
  SPID=$!
fi
echo "bp-prod server pid=$SPID port=$PORT trace=${LEG_TRACE:-0}"

READY=0
for i in $(seq 1 150); do   # 150 x 4s = 10 min for 8B load
  if curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1; then READY=1; break; fi
  kill -0 "$SPID" 2>/dev/null || break
  sleep 4
done
if [ "$READY" != "1" ]; then
  echo "OBSERVE_SERVER_NOT_READY"; tail -30 "$SLOG"; stop_server "$SPID"; exit 1
fi
curl -s http://127.0.0.1:$PORT/health; echo " <- health"

# ---- streaming probe (10 sequential requests, client-side accounting) ----
"$PY" "$W/tests/leg_stream_probe.py" --port $PORT --model qwen3-8b --leg $LEG \
  > "$PLOG" 2>&1
PROBE_EXIT=$?
echo "probe exit=$PROBE_EXIT"; cat "$PLOG"

# ---- stop server ----------------------------------------------------------
stop_server "$SPID"
tail -3 "$SLOG"

grep -q "##autohelix\[$LEG"'_decode_ms_tok=' "$PLOG" || { echo "OBSERVE_NO_METRIC"; exit 1; }
exit 0
