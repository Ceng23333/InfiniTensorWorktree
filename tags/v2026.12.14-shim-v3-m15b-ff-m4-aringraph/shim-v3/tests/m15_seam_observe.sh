#!/bin/bash
set -u
set -o pipefail
# shim-profile-8b — seam-leg observe driver (stage-1 TP1; S0 verdict:
# tp4 blocked, see profile/m15_tp4_recon.md). Clones the M15 G-A harness:
# takeover preflight -> production OpenAI server on the L1 seam
# (model_backend="shim", V instance, paged, graphs-off, B=1, prefix
# caching OFF) -> tests/leg_stream_probe.py (10 seq streaming, 128 tok,
# client-side accounting) -> TERM+KILL tree -> emit
#   ##autohelix[shim_decode_ms_tok=<p50>] + diag_* lines
# and refresh profile/autohelix_request.json (hypotheses H1-H6 seeded
# verbatim; statuses read from profile/m15_attribution.json when present).
# LEG_TRACE=1 wraps the server in hcTracer -t api,stream (S3 vertex run).
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
QREPO=$W/InfiniTensorWorktree-qwen3-235b
IL=$QREPO/InfiniLM
MODEL=/private/zenghua/Qwen3-8B
PORT=${PORT:-8892}
LEG=shim
WLOGDIR=$S/logs/shimprof
mkdir -p "$WLOGDIR" "$S/profile"
TAG=$(date +%Y%m%d%H%M%S)
SLOG=$WLOGDIR/server_$TAG.log
PLOG=$WLOGDIR/probe_$TAG.json
ARM=${ARM:-fallback}   # fallback | e2 (S4 diag only; restore after, R-C/R-G)

source $W/env_v3.sh >/dev/null 2>&1 || true
export PYTHONPATH=$S:$S/tests:$IL/python:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$IL/python/infinicore/lib:$IL/python/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native   # F-M9-8a
export HCCL_SOCKET_IFNAME=eth0
export INFINILM_SHIM_BACKEND=1
export INFINITORCH_SHIM_ROOT=$S
export INFINITORCH_M15_INSTANCE=vllm
if [ "$ARM" = "e2" ]; then
  # S4 diagnostic arm: E2 exposure + kernel REQUIRE (restored-runtime ctor
  # risk R-G: verify native path ctor before trusting numbers; restore after)
  export INFINITORCH_M15_E2=1
  export VLLM_COMPAT_IL_REQUIRE_IL_KERNEL=1
else
  export INFINITORCH_M15_E2=0
fi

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
[ "$BUSY" = "0" ] || { echo "SHIMPROF_GPU_BUSY"; ht-smi | tail -14; exit 1; }
echo "preflight clean"

echo "== server up $(date +%H:%M:%S) arm=$ARM trace=${LEG_TRACE:-0}"
if [ "${LEG_TRACE:-0}" = "1" ]; then
  HCTRACER_BIN=/opt/hpcc-3.9.0/bin/hcTracer
  TRDIR=$S/tracer_out_shimprof/$(date +%Y%m%d%H%M%S)
  mkdir -p "$TRDIR"
  ( cd "$TRDIR" && \
    nohup "$HCTRACER_BIN" -t api,stream --odname raw --name shim_seam_$ARM \
      env $PY $IL/python/infinilm/server/inference_server.py \
      --model $MODEL --model-backend shim --enable-paged-attn --cache-type paged \
      --num-blocks 128 --block-size 256 --max-batch-size 1 \
      --disable-prefix-caching --ignore-eos \
      --host 127.0.0.1 --port $PORT \
      > "$SLOG" 2>&1 & echo $! > "$TRDIR/server.pid" )
  SPID=$(cat "$TRDIR/server.pid")
  echo "$TRDIR" > "$WLOGDIR/trace_dir_$TAG"
  echo "trace dir: $TRDIR"
else
  nohup env $PY $IL/python/infinilm/server/inference_server.py \
      --model $MODEL --model-backend shim --enable-paged-attn --cache-type paged \
      --num-blocks 128 --block-size 256 --max-batch-size 1 \
      --disable-prefix-caching --ignore-eos \
      --host 127.0.0.1 --port $PORT \
      > "$SLOG" 2>&1 &
  SPID=$!
fi

READY=0
for i in $(seq 1 240); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { READY=1; break; }
  kill -0 $SPID 2>/dev/null || break; sleep 5
done
if [ "$READY" != "1" ]; then
  echo "SHIMPROF_SERVER_NOT_READY"; tail -30 "$SLOG" | cut -c1-300
  kill_tree $SPID; exit 1
fi
sleep 10

echo "== probe $(date +%H:%M:%S)"
LEG_PROBE_OUT=$PLOG $PY $S/tests/leg_stream_probe.py \
  --port $PORT --model qwen3-8b --leg $LEG \
  --dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl
RC=$?
kill_tree $SPID
sleep 3
pkill -9 -f inference_server.py 2>/dev/null
[ "$RC" = "0" ] || { echo "SHIMPROF_PROBE_FAIL rc=$RC"; exit 1; }

# ---- diag lines + autohelix_request refresh (single writer) --------------
/opt/conda/bin/python - "$PLOG" "$ARM" <<'PYEOF'
import json, sys, os
plog, arm = sys.argv[1], sys.argv[2]
W = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
d = json.load(open(plog))
p50 = d["decode_ms_per_tok_p50"]
rows = d.get("rows", [])
dec = sorted(x["decode_ms_per_tok"] for x in rows if "error" not in x)
p90 = dec[min(len(dec)-1, int(round(0.9*(len(dec)-1))))] if dec else None
ttft = [x["ttft_s"]*1000.0 for x in rows if "error" not in x]
kb = 1 if os.environ.get("INFINITORCH_M15_E2") == "1" else 0
print(f"diag_decode_p90_ms={p90:.4f}" if p90 else "diag_decode_p90_ms=NA")
print(f"diag_ttft_mean_ms={sum(ttft)/len(ttft):.2f}" if ttft else "diag_ttft_mean_ms=NA")
print(f"diag_tp=1")
print(f"diag_kernel_bound={kb}")
print(f"diag_arm={arm}")

# profile/autohelix_request.json — hypotheses H1-H6 seeded verbatim
# (plan section "Architecture + hypothesis map"); statuses come from the
# attribution doc when the S3 vertex has been run.
attr = None
apath = os.path.join(W, "profile", "m15_attribution.json")
if os.path.exists(apath):
    try: attr = json.load(open(apath))
    except Exception: attr = None
HYP = [
 {"id":"H1","mechanism":"shim python/adapter overhead — E1 consumption + from_blob bookkeeping per step","lever":"L-stitch","status":"needs-attribution","evidence_ms_per_tok":None},
 {"id":"H2","mechanism":"fallback eager attention dominates the decode step","lever":None,"status":"needs-attribution","evidence_ms_per_tok":None,"note":"diagnostic; fix = vendor rebuild (outside spec)"},
 {"id":"H3","mechanism":"pool-boundary copies + per-step output readback","lever":"L-appbatch / L-bridge","status":"needs-attribution","evidence_ms_per_tok":None},
 {"id":"H4","mechanism":"cross-rank sync/skew, barrier waits per step","lever":"L-ranksync (+L-tp4 if S0 gap)","status":"blocked-tp4","evidence_ms_per_tok":None,"note":"S0: seam is TP1-only; TP4 = M15b sharding work"},
 {"id":"H5","mechanism":"server scheduler pacing gaps","lever":"L-sched","status":"needs-attribution","evidence_ms_per_tok":None},
 {"id":"H6","mechanism":"kernel-bound slower than fallback (TP1 hint 196.66>182.54) — inverts at TP4?","lever":None,"status":"needs-attribution","evidence_ms_per_tok":None,"note":"S4 diag arm; TP4 variant blocked by S0"},
]
if attr:
    for h in HYP:
        a = (attr.get("hypotheses") or {}).get(h["id"]) or {}
        if a: h["status"] = a.get("status", h["status"]); h["evidence_ms_per_tok"] = a.get("evidence_ms_per_tok")
doc = {
 "schema": "autohelix-request (shim-profile-8b seam-leg variant)",
 "campaign_id": "shim-profile-8b",
 "stage": "stage1-tp1 (S0 verdict: tp4 blocked -> L-tp4 backlog)",
 "metric": {"name": "shim_decode_ms_tok", "value": p50,
            "semantics": "seam-hosted V instance (model_backend=shim), paged, "
                         "graphs-off, B=1, TP1, fallback decode; 10 sequential "
                         "streaming requests, 128 tok, client-side accounting"},
 "arm": arm, "kernel_bound": kb,
 "hypotheses": {h["id"]: h for h in HYP},
 "levers": [h["lever"] for h in HYP if h.get("lever") and h["status"].startswith(("confirmed","needs"))],
 "top_path": (attr or {}).get("top_path"),
 "top_path_status": (attr or {}).get("top_path_status", "insufficient_evidence"),
 "attribution_source": (attr or {}).get("provenance", "none — S3 vertex pending (hcTracer api,stream)"),
 "latency_json": plog,
}
json.dump(doc, open(os.path.join(W, "profile", "autohelix_request.json"), "w"), indent=1)
PYEOF
echo "SHIMPROF_OBSERVE_DONE rc=0 $(date +%T)"
exit 0
