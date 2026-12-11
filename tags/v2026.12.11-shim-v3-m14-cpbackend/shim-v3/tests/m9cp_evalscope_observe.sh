#!/usr/bin/env bash
# CP campaign observe — EVALSCOPE as the campaign measurement tool (operator
# decision 2026-12-09, revised same day: CPB engaged-parallel arm is DROPPED;
# the campaign observes the CP captured-paged server under evalscope exactly
# like the fiducial leg that produced the 41.84 baseline).
#
# Flow (mirrors tests/run_evalscope_paged.sh, campaign-owned artifacts):
#   takeover pkill (script-file form, F-M9-8d) -> start CP server
#   (tests/eval_8b_server_paged.py, capture-once, port 8807,
#   EVAL_PAGED_LATENCY_OUT=$W/artifacts/m9/m9cp_observe_latency.json)
#   -> wait ready -> health -> evalscope general_qa gsm8k200 LIMIT=10
#   max_tokens=128 temperature=0 (sequential default batch) -> TERM+KILL
#   server (SIGTERM flushes its latency JSON) -> parse JSON -> emit
#   ##autohelix[cp_decode_ms_tok=<decode_ms_per_tok_p50>] + diag_* lines.
#
# Metric semantics (the server's own accounting, == fiducial 41.84):
# per-request decode ms/tok = decode loop wall / dec.step calls; metric =
# p50 over the 10 sequential requests. Sanity gates: 10 requests, 0 errors,
# 1280 gen tokens.
#
# M9CP_TRACE 1 = start the server under hcTracer -t api,stream (V-trace vertex)
set -u
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export M9_IC_GEMM=1
export INFINILM_MARS_GEMM_BACKEND=infiniops
export MODEL_DIR=/private/zenghua/Qwen3-8B
export HCCL_SOCKET_IFNAME=eth0
export PYTHONUNBUFFERED=1
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
DATA=/private/zenghua/evaldata/gsm8k200
PORT=8807
SRV=eval_8b_server_paged.py
SLOG=$W/logs/m9/m9cp_observe_server.log
ELOG=$W/logs/m9/m9cp_observe_eval.log
LATOUT=$W/artifacts/m9/m9cp_observe_latency.json
WORKDIR=$W/workdir/m9cp_observe
mkdir -p "$W/logs/m9" "$W/artifacts/m9" "$WORKDIR"

DARGS='{"general_qa": {"local_path": "'$DATA'", "prompt_template": "{question}\nAnswer directly with the final numeric value only (a single number), no explanation.", "metric_list": ["BLEU", "Rouge"]}}'
GEN='{"max_tokens": 128, "temperature": 0}'
LIMIT=10

collect_tree () {
  local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0
  local k
  for k in $KIDS; do echo "$k"; collect_tree "$k"; done
}

stop_server () { # $1 pid — TERM (flushes latency JSON) then KILL, incl. tree
  local TREE; TREE=$(collect_tree "$1")
  kill "$1" 2>/dev/null; sleep 5; kill -9 "$1" 2>/dev/null
  local c
  for c in $TREE; do kill -9 "$c" 2>/dev/null; done
  sleep 2
}

# ---- takeover discipline -------------------------------------------------
pkill -9 -f eval_8b_server 2>/dev/null; sleep 3

# ---- start the CP server (optionally tracer-wrapped) ---------------------
rm -f "$LATOUT"
cd "$W"
if [ "${M9CP_TRACE:-0}" = "1" ]; then
  HCTRACER_BIN=/opt/hpcc-3.9.0/bin/hcTracer
  TRDIR=$W/tracer_out_cp/$(date +%Y%m%d%H%M%S)
  mkdir -p "$TRDIR"
  ( cd "$TRDIR" && \
    env EVAL_PAGED_LATENCY_OUT=$LATOUT \
        nohup "$HCTRACER_BIN" -t api,stream --odname raw --name m9cp \
        "$PY" "$W/tests/$SRV" $PORT $W \
        > "$SLOG" 2>&1 & echo $! > "$TRDIR/server.pid" )
  SPID=$(cat "$TRDIR/server.pid")
  echo "trace dir: $TRDIR"
else
  env EVAL_PAGED_LATENCY_OUT=$LATOUT \
      nohup $PY "$W/tests/$SRV" $PORT $W > "$SLOG" 2>&1 &
  SPID=$!
fi
echo "cp server pid=$SPID port=$PORT trace=${M9CP_TRACE:-0}"

READY=0
for i in $(seq 1 150); do   # 150 x 4s = 10 min for 8B load + capture
  if grep -q "ready in" "$SLOG" 2>/dev/null; then READY=1; break; fi
  kill -0 "$SPID" 2>/dev/null || break
  sleep 4
done
if [ "$READY" != "1" ]; then
  echo "OBSERVE_SERVER_NOT_READY"; tail -30 "$SLOG"; stop_server "$SPID"; exit 1
fi
curl -s http://127.0.0.1:$PORT/health; echo " <- health"

# ---- evalscope (identical dataset/limits as the fiducial CP leg) ---------
$PY -m evalscope.cli.cli eval \
  --model qwen3-8b-legCP-paged --api-url http://127.0.0.1:$PORT/v1 \
  --api-key EMPTY --datasets general_qa --dataset-args "$DARGS" \
  --generation-config "$GEN" --limit $LIMIT \
  --timeout 600 --work-dir "$WORKDIR" > "$ELOG" 2>&1
ES_EXIT=$?
echo "evalscope exit=$ES_EXIT"

# ---- stop server (flushes latency JSON), then parse ----------------------
stop_server "$SPID"
tail -3 "$SLOG"

"$PY" - "$LATOUT" "$ES_EXIT" <<'PYEOF'
import json, sys, os
lat_out, es_exit = sys.argv[1], int(sys.argv[2])
W = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
if not os.path.exists(lat_out):
    print("OBSERVE_NO_LATENCY_JSON"); sys.exit(1)
d = json.load(open(lat_out))
reqs = d.get("request_count", 0)
errs = d.get("errors", 0)
toks = d.get("total_gen_tokens", 0)
p50 = d.get("decode_ms_per_tok_p50")
if es_exit != 0 or reqs != 10 or errs != 0 or toks != 1280 or not p50:
    print(f"OBSERVE_SANITY_FAIL es_exit={es_exit} reqs={reqs} errs={errs} tok={toks} p50={p50}")
    sys.exit(1)
# profile/autohelix_request.json — ranked lever evidence; the attribution
# doc (V-trace vertex output) is the single source of truth for top_path.
attr = None
attr_path = os.path.join(W, "profile", "m9cp_attribution.json")
if os.path.exists(attr_path):
    try:
        attr = json.load(open(attr_path))
    except Exception:
        attr = None
if attr:
    levers = attr.get("levers", [])
    top = attr.get("top_path")
    top_status = attr.get("top_path_status", "insufficient_evidence")
else:
    levers = [
        {"lever": "L-roll", "kind": "source",
         "mechanism": "rolling contiguous KV scratch (append-once row-write; re-gather only on table discontinuity)",
         "evidence_ms_per_tok": None, "status": "needs-attribution"},
        {"lever": "L-sync", "kind": "source",
         "mechanism": "single end-of-step ic sync + targeted pre-read syncs",
         "evidence_ms_per_tok": None, "status": "needs-attribution"},
        {"lever": "L-stitch", "kind": "source",
         "mechanism": "collapse torch<->ic handoffs; pinned staging per segment boundary",
         "evidence_ms_per_tok": None, "status": "needs-attribution"},
        {"lever": "L-appbatch", "kind": "source",
         "mechanism": "append write shape: staged buffer + single strided copy per layer",
         "evidence_ms_per_tok": None, "status": "needs-attribution"},
    ]
    top = None
    top_status = "insufficient_evidence"
doc = {
    "schema": "autohelix-request (m9cp evalscope CP-leg variant)",
    "campaign_id": "cp-profile-8b",
    "metric": {"name": "cp_decode_ms_tok", "value": p50,
               "semantics": "CP captured-paged server under evalscope, "
                            "10 sequential requests, decode p50 (fiducial "
                            "41.84 accounting)"},
    "phases": (attr or {}).get("phases", {}),
    "attribution_source": (attr or {}).get("provenance", "none — run the V-trace vertex"),
    "top_path": top,
    "top_path_status": top_status,
    "top_path_mechanism_note": (attr or {}).get("top_path_mechanism_note"),
    "levers": levers,
    "latency_json": lat_out,
}
os.makedirs(os.path.join(W, "profile"), exist_ok=True)
json.dump(doc, open(os.path.join(W, "profile", "autohelix_request.json"), "w"), indent=1)
print(f"##autohelix[cp_decode_ms_tok={p50}]")
print(f"diag_decode_p90_ms={d.get('decode_ms_per_tok_p90')}")
print(f"diag_decode_mean_ms={d.get('decode_ms_per_tok_mean')}")
print(f"diag_prefill_ms_per_tok_mean={d.get('prefill_ms_per_tok_mean')}")
print(f"diag_e2e_s_mean={d.get('e2e_seconds_mean')}")
print(f"diag_top_path={doc['top_path']}")
print("READY")
sys.exit(0)
PYEOF
status=$?
[ $status -ne 0 ] && exit 1
exit 0
