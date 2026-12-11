#!/usr/bin/env bash
# VL-PROD leg observe — vendored mars vLLM PRODUCTION entry (`vllm serve`,
# v0.30.0 mars build, OpenAI server) under the fiducial streaming workload.
# Same discipline as leg_bp_prod_observe.sh; LEG_TRACE=1 wraps the server in
# hcTracer -t api,stream. VLLM_ENABLE_V1_MULTIPROCESSING=0 keeps EngineCore
# in-process so the tracer sees the kernels (verify non-trivial event count
# in the peek step; F-M9-19f orphan sweep is belt-and-braces either way).
set -u
PY=/opt/conda/bin/python
VLLM=/opt/conda/bin/vllm
MODEL=/private/zenghua/Qwen3-8B
PORT=8822
LEG=VLprod
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
SLOG=$W/logs/m9/leg_vl_prod_server.log
PLOG=$W/logs/m9/leg_vl_prod_probe.log
mkdir -p "$W/logs/m9" "$W/tracer_out_cp"

source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
# fix 2026-12-09: env_v3.sh re-exports W to the xstream root; re-pin to shim-v3
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
export HPCC_PATH=/opt/hpcc
export HCCL_SOCKET_IFNAME=eth0
export PYTHONUNBUFFERED=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0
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

# ---- takeover discipline (incl. F-M9-19f VLLM:: orphan sweep) -------------
pkill -9 -f eval_8b_server 2>/dev/null; sleep 2
pkill -9 -f "vllm serve" 2>/dev/null
pkill -9 -f "VLLM::" 2>/dev/null; sleep 3

# ---- start the production vllm server (optionally tracer-wrapped) --------
VL_ARGS="serve $MODEL --host 127.0.0.1 --port $PORT --max-model-len 2048"
if [ "${LEG_TRACE:-0}" = "1" ]; then
  HCTRACER_BIN=/opt/hpcc-3.9.0/bin/hcTracer
  TRDIR=$W/tracer_out_cp/leg_${LEG}_$(date +%Y%m%d%H%M%S)
  mkdir -p "$TRDIR"
  ( cd "$TRDIR" && \
    nohup "$HCTRACER_BIN" -t api,stream --odname raw --name leg_$LEG \
      "$VLLM" $VL_ARGS > "$SLOG" 2>&1 & echo $! > "$TRDIR/server.pid" )
  SPID=$(cat "$TRDIR/server.pid")
  echo "trace dir: $TRDIR"
else
  nohup "$VLLM" $VL_ARGS > "$SLOG" 2>&1 &
  SPID=$!
fi
echo "vl-prod server pid=$SPID port=$PORT trace=${LEG_TRACE:-0}"

READY=0
for i in $(seq 1 150); do   # 150 x 4s = 10 min for 8B load
  if curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1; then READY=1; break; fi
  kill -0 "$SPID" 2>/dev/null || break
  sleep 4
done
if [ "$READY" != "1" ]; then
  echo "OBSERVE_SERVER_NOT_READY"; tail -30 "$SLOG"
  stop_server "$SPID"; pkill -9 -f "VLLM::" 2>/dev/null
  exit 1
fi
curl -s http://127.0.0.1:$PORT/health; echo " <- health"

# ---- streaming probe (10 sequential requests, client-side accounting) ----
"$PY" "$W/tests/leg_stream_probe.py" --port $PORT --model "$MODEL" --leg $LEG \
  > "$PLOG" 2>&1
PROBE_EXIT=$?
echo "probe exit=$PROBE_EXIT"; cat "$PLOG"

# ---- stop server + orphan sweep ------------------------------------------
stop_server "$SPID"
pkill -9 -f "VLLM::" 2>/dev/null
tail -3 "$SLOG"

grep -q "##autohelix\[$LEG"'_decode_ms_tok=' "$PLOG" || { echo "OBSERVE_NO_METRIC"; exit 1; }
exit 0
