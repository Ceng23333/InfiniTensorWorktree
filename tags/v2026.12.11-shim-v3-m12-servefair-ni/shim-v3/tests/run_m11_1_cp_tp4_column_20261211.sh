#!/bin/bash
set -u
# M11.1 WORK ITEM 4 (THE GATE) -- CP-TP4 SERVED COLUMN over the Section-A I/O ladder.
# 2026-12-11. cards 4-7, :8813.
#
# One capture-once CP-TP4 server (tests/m11_cp_tp4_server.py = the arm-CP HTTP shell
# around the campaign's CapturedTP4, iter-4 L-lockstepspan tree, UNMODIFIED). Per
# cell the driver:
#   (1) POST /admin/warm {"positions": N}  builds the per-(layer,s) attention graphs
#       AHEAD of traffic, span by span (per-span pools + 4-rank lockstep barriers),
#       then re-proves captured-vs-TP4-eager parity + cross-rank votes at that
#       context length. Fail closed: parity fail -> column stops, cell not served.
#   (2) POST /admin/begin {"cell": <wn>}   resets per-cell stats
#   (3) evalscope general_qa LIMIT=10 greedy P=1 -- same args as the BP/VL legs
#   (4) GET /admin/stats                    -> row (appended to cp_tp4_column.jsonl)
#
# Warm targets bound every prompt of the cell: the dataset's first-10 rows plus the
# instruction suffix tokenize to max 127 / 2592 / 5019 tokens (the servers see 16
# fewer per request), + max_tokens + margin -> no lazy build inside measured traffic
# (a lazy build, if any, is counted: lazy_build_requests).
#
# Cells run in increasing context so graphs only accumulate. Re-run a subset with
#   CP_CELLS="in4k_512:<dset>:512:5600" CP_APPEND=1 bash tests/<this>
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export MODEL_DIR=/private/zenghua/Qwen3-8B
export HCCL_SOCKET_IFNAME=eth0
export M9_IC_GEMM=1
export PYTHONUNBUFFERED=1
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
TAG=m11_1_cp_tp4_column_20261211
MDIR=$W/artifacts/m9/$TAG
LDIR=$W/logs/m9/$TAG
mkdir -p "$MDIR" "$LDIR"
RES=$MDIR/cp_tp4_column.jsonl
[ "${CP_APPEND:-0}" = "1" ] || : > "$RES"
D0=/private/zenghua/evaldata/gsm8k200
D2=/private/zenghua/evaldata/gsm8k200-ctx2k
D4=/private/zenghua/evaldata/gsm8k200-ctx4k
TPL='{question}\nAnswer directly with the final numeric value only (a single number), no explanation.'
PORT=8813
MID=qwen3-8b-matrixCP-tp4
SERVER=tests/m11_cp_tp4_server.py
SLOG=$LDIR/CP_TP4_server.log
STATS=$MDIR/CP_TP4_server.stats.json
SWEEP_LOG=$W/logs/m9/m11_1_graphfair_sweep_20261211/launcher.log
#                cell      dataset max_tokens warm_positions
CELLS_DEFAULT="fid128:$D0:128:384 in2k_128:$D2:128:2752 in2k_512:$D2:512:3136 in4k_128:$D4:128:5184 in4k_512:$D4:512:5600"
read -r -a CELLS <<< "${CP_CELLS:-$CELLS_DEFAULT}"

wait_ready () { local READY=0; for i in $(seq 1 180); do
  grep -q "ready in" "$1" 2>/dev/null && { READY=1; break; }
  kill -0 "$2" 2>/dev/null || break; sleep 5; done; [ "$READY" = "1" ]; }
collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0
  local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
stop_server () { local TREE; TREE=$(collect_tree "$1")
  kill "$1" 2>/dev/null; sleep 8; kill -9 "$1" 2>/dev/null
  local c; for c in $TREE; do kill -9 "$c"; done; sleep 2; }

# ---- sequencing gate: never overlap the BP/VL fair sweep (measured phases must not
#      share the host; this preflight also pkills eval_8b_server) ----
if [ "${CP_WAIT_SWEEP:-1}" = "1" ]; then
  echo "waiting for fair-sweep marker in $SWEEP_LOG  $(date +%H:%M:%S)"
  for i in $(seq 1 720); do
    grep -q "M11_1_GRAPHFAIR_SWEEP_DONE" "$SWEEP_LOG" 2>/dev/null && break
    sleep 30
  done
  grep -q "M11_1_GRAPHFAIR_SWEEP_DONE" "$SWEEP_LOG" 2>/dev/null || { echo "CP_SWEEP_WAIT_TIMEOUT"; exit 1; }
fi
if pgrep -f 'run_m11_1_graphfair_sweep' >/dev/null 2>&1; then echo "CP_SWEEP_STILL_RUNNING"; exit 1; fi
echo "sweep marker seen $(date +%H:%M:%S)"

# ---- preflight: clean GPUs or fail closed (retries: memory release can lag) ----
pkill -9 -f m11_cp_tp4_server 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null
pkill -9 -f 'VLLM::' 2>/dev/null; sleep 5
BUSY=1
for i in $(seq 1 12); do
  if ! ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then BUSY=0; break; fi
  sleep 15
done
[ "$BUSY" = "0" ] || { echo "CP_GPU_BUSY"; ht-smi 2>/dev/null | tail -14; exit 1; }
echo "preflight clean $(date +%H:%M:%S)"

# ---- server (frozen tree untouched; arena + chunked prefill are env knobs) ----
cd "$W"
rm -f "$STATS"
env CP_TP4_MAXLEN=8192 CP_TP4_PREFILL_CHUNK=1024 CP_TP4_IGNORE_EOS=1 CP_TP4_PARITY=1 \
  EVAL_CP_TP4_LATENCY_OUT=$STATS \
  nohup $PY $SERVER $PORT > "$SLOG" 2>&1 < /dev/null &
SPID=$!
if ! wait_ready "$SLOG" "$SPID"; then
  echo "CP_TP4_SERVER_NOT_READY"; tail -40 "$SLOG" | cut -c1-400
  echo "{\"leg\":\"CP\",\"tp\":4,\"graph\":true,\"server_not_ready\":true,\"sanity\":false}" >> "$RES"
  stop_server "$SPID"; exit 1
fi
READY=$(grep -oE 'ready in [0-9]+' "$SLOG" | head -1 | awk '{print $3}')
curl -s http://127.0.0.1:$PORT/health 2>/dev/null | head -c 600; echo
echo "CP-TP4 server ready in ${READY}s (pid $SPID)  $(date +%H:%M:%S)"

# ---- HTTP smoke through evalscope's OWN parse path (OpenAI SDK client -> ChatCompletion
#      -> evalscope.models.utils.openai.model_output_from_openai). Attempt 1 of this column
#      was rejected by that parser (usage.total_tokens missing) after the engine had
#      generated correct tokens; the smoke must therefore be the real contract, not a
#      status-code probe. ----
SMK_RC=0
$PY - "$PORT" > "$LDIR/smoke.out" 2> "$LDIR/smoke.err" <<'PYEOF' || SMK_RC=$?
import sys
from openai import OpenAI
from evalscope.models.utils.openai import model_output_from_openai, chat_choices_from_openai
port = int(sys.argv[1])
cli = OpenAI(base_url="http://127.0.0.1:%d/v1" % port, api_key="EMPTY", timeout=900, max_retries=0)
c = cli.chat.completions.create(model="qwen3-8b-matrixCP-tp4",
                                messages=[{"role": "user", "content": "1+1="}],
                                max_tokens=16, temperature=0)
o = model_output_from_openai(c, chat_choices_from_openai(c, []))   # what evalscope runs
assert o.usage.output_tokens == 16 and o.usage.input_tokens == 4, o.usage
print("HTTP_SMOKE_OK completion_tokens=%d prompt_tokens=%d total_tokens=%d text=%r"
      % (o.usage.output_tokens, o.usage.input_tokens, o.usage.total_tokens, c.choices[0].message.content[:40]))
PYEOF
if [ "$SMK_RC" != "0" ]; then
  echo "CP_HTTP_SMOKE_FAIL (evalscope-contract)"; cat "$LDIR/smoke.out" "$LDIR/smoke.err" | tail -25 | cut -c1-400
  tail -20 "$SLOG" | cut -c1-400
  echo "{\"leg\":\"CP\",\"tp\":4,\"graph\":true,\"http_smoke_fail\":true,\"sanity\":false}" >> "$RES"
  stop_server "$SPID"; exit 1
fi
cat "$LDIR/smoke.out"

for C in "${CELLS[@]}"; do
  IFS=: read -r WN DSET MT WPOS <<< "$C"
  MT=${MT// /}; WPOS=${WPOS// /}
  echo; echo "=== CP-TP4 SERVED $WN (maxtok=$MT, warm<$WPOS) $(date +%H:%M:%S) ==="
  # liveness watchdog: the driver is the only client and the server should be idle
  # here, so /health must answer at once. A hung server must not eat hours of
  # curl/evalscope timeout (the handler thread is single-threaded).
  if ! curl -s --max-time 90 http://127.0.0.1:$PORT/health >/dev/null 2>&1; then
    echo "CP_TP4_SERVER_UNRESPONSIVE before $WN"; tail -30 "$SLOG" | cut -c1-400
    echo "{\"leg\":\"CP\",\"tp\":4,\"graph\":true,\"workload\":\"$WN\",\"server_unresponsive\":true,\"sanity\":false}" >> "$RES"
    break
  fi
  WJ=$MDIR/CP_TP4_${WN}.warm.json
  curl -s --max-time 7200 -X POST http://127.0.0.1:$PORT/admin/warm \
    -H 'Content-Type: application/json' -d "{\"positions\": $WPOS}" > "$WJ" 2>/dev/null
  if ! kill -0 "$SPID" 2>/dev/null; then
    echo "CP_TP4_SERVER_DIED during warm"; tail -30 "$SLOG" | cut -c1-400
    echo "{\"leg\":\"CP\",\"tp\":4,\"graph\":true,\"workload\":\"$WN\",\"server_died\":\"warm\",\"sanity\":false}" >> "$RES"
    break
  fi
  WOK=$($PY -c "import json,sys; d=json.load(open(sys.argv[1])); print('1' if d.get('ok') else '0')" "$WJ" 2>/dev/null || echo 0)
  if [ "$WOK" != "1" ]; then
    echo "CP_TP4_WARM_PARITY_FAIL"; head -c 2500 "$WJ"; echo; tail -20 "$SLOG" | cut -c1-400
    echo "{\"leg\":\"CP\",\"tp\":4,\"graph\":true,\"workload\":\"$WN\",\"warm_parity_fail\":true,\"sanity\":false}" >> "$RES"
    break
  fi
  echo "warm ok $(date +%H:%M:%S): $(head -c 700 "$WJ")"

  curl -s --max-time 120 -X POST http://127.0.0.1:$PORT/admin/begin \
    -H 'Content-Type: application/json' -d "{\"cell\":\"$WN\"}" > /dev/null 2>&1
  T0=$(date +%s)
  $PY -m evalscope.cli.cli eval \
    --model "$MID" --api-url "http://127.0.0.1:$PORT/v1" --api-key EMPTY \
    --datasets general_qa \
    --dataset-args "{\"general_qa\": {\"local_path\": \"$DSET\", \"prompt_template\": \"$TPL\", \"metric_list\": [\"BLEU\", \"Rouge\"]}}" \
    --generation-config "{\"max_tokens\": $MT, \"temperature\": 0}" \
    --limit 10 --eval-batch-size 1 --timeout 900 \
    --work-dir "$W/workdir/m11_1_CP_TP4_${WN}" \
    > "$LDIR/CP_TP4_${WN}.log" 2>&1
  RC=$?; T1=$(date +%s)
  echo "CP $WN eval exit=$RC wall=$((T1-T0))s  $(date +%H:%M:%S)"
  STJ=$MDIR/CP_TP4_${WN}.stats.json
  curl -s --max-time 120 http://127.0.0.1:$PORT/admin/stats > "$STJ" 2>/dev/null
  $PY - "$WN" "$MT" "$RC" "$((T1-T0))" "$READY" "$STJ" "$WJ" "$RES" <<'PYEOF'
import json, sys
wn, mtok, rc, wall, ready = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
st_path, w_path, res = sys.argv[6], sys.argv[7], sys.argv[8]
try:
    st = json.load(open(st_path)); w = json.load(open(w_path))
    pr = w.get("probes", []); sv = st.get("server", {}); pv = st.get("provenance", {})
    row = {"leg": "CP", "tp": 4, "graph": True, "workload": wn, "max_tokens": mtok, "limit": 10,
           "surface": "captured TP4 server (CapturedTP4 iter-4 tree, unmodified; thread-per-rank cards 4-7; capture-once)",
           "accounting": "server-internal; per request decode_ms_per_tok = rank-0 decode-loop wall / nsteps; cell = p50 over requests",
           "evalscope_rc": rc, "evalscope_wall_s": wall, "ready_s": int(ready) if ready else None,
           "warm_positions": w.get("positions_covered"), "warm_target": w.get("target"),
           "warm_s": w.get("wall_s_incl_probes"),
           "warm_spans": (w.get("per_rank") or [{}])[0].get("spans"),
           "span_wall_s": (w.get("per_rank") or [{}])[0].get("span_wall_s"),
           "requests": st.get("request_count"), "gen_tokens": st.get("total_gen_tokens"),
           "decode_p50": st.get("decode_ms_per_tok_p50"), "decode_p90": st.get("decode_ms_per_tok_p90"),
           "decode_mean": st.get("decode_ms_per_tok_mean"), "decode_step_p50_mean": st.get("decode_step_p50_mean"),
           "prefill_ms_tok_mean": st.get("prefill_ms_per_tok_mean"),
           "prompt_tok_total": st.get("prefill_prompt_tokens_total"),
           "e2e_s": st.get("e2e_seconds_mean"), "errors": st.get("errors", 0),
           "votes_mismatch_requests": st.get("votes_mismatch_requests", 0),
           "lazy_build_requests": st.get("lazy_build_requests", 0),
           "eos_suppressed": st.get("eos_suppressed", 0),
           "parity": {p["label"]: {"bitwise_vs_eager_tokens": p["bitwise_vs_eager_tokens"],
                                   "votes_match": p["votes_match"], "steps_compared": p["steps_compared"],
                                   "eager_step_ms_p50": p.get("eager_step_ms_p50"),
                                   "captured_step_ms_p50": p.get("captured_step_ms_p50")} for p in pr},
           "parity_ok": w.get("ok"),
           "attn_graphs_per_rank": w.get("attn_graphs_per_rank"),
           "attn_eager_fallbacks_per_rank": w.get("attn_eager_fallbacks_per_rank"),
           "base_graphs_per_rank": sv.get("base_graphs_per_rank"),
           "reserved_gb_per_rank": sv.get("reserved_gb_per_rank"),
           "gpu_used_mib": {str(k): v.get("used_mib") for k, v in (st.get("gpu_mem_mib") or {}).items() if int(k) >= 4},
           "captured_md5": pv.get("md5", {}).get("vendored_vllm/m9_tp4_captured.py"),
           "server_md5": pv.get("md5", {}).get("tests/m11_cp_tp4_server.py"),
           "maxlen": pv.get("maxlen"), "prefill_chunk": pv.get("prefill_chunk"), "ignore_eos": pv.get("ignore_eos"),
           "per_request_decode_ms_per_tok": [r.get("decode_ms_per_tok") for r in st.get("requests_detail", [])],
           "per_request_prompt_tokens": [r.get("prompt_tokens") for r in st.get("requests_detail", [])]}
    row["sanity"] = bool(rc == 0 and row["requests"] == 10 and row["gen_tokens"] == 10 * mtok
                         and not row["errors"] and not row["votes_mismatch_requests"]
                         and row["parity_ok"] is True)
except Exception as e:
    row = {"leg": "CP", "tp": 4, "graph": True, "workload": wn, "max_tokens": mtok,
           "parse_error": str(e), "sanity": False}
open(res, "a").write(json.dumps(row) + "\n")
print("ROW:", json.dumps(row))
PYEOF
  if ! kill -0 "$SPID" 2>/dev/null; then
    echo "CP_TP4_SERVER_DIED during $WN"; tail -30 "$SLOG" | cut -c1-400; break
  fi
done

stop_server "$SPID"; sleep 2
pkill -9 -f m11_cp_tp4_server 2>/dev/null
echo; echo "CP_TP4_COLUMN_DONE rows:"; wc -l "$RES"
cat "$RES"
