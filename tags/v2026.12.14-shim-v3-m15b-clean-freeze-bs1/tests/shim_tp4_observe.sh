#!/bin/bash
set -u
set -o pipefail
# shim-tp4-8b — TP4 shim-leg observe driver (P1 of PLAN-M15b-SHIM-TP4-AUTOHELIX-LOOP).
# Clones the m15_seam_observe.sh harness at TP4 (--tp 4, cards 0-3) with the
# R-H' GENUINE-4-RANK proofs, fail-closed BEFORE the probe:
#   (a) ht-smi: resident memory >= 3000 MiB on EACH of cards 0-3 AND
#       < 1000 MiB on cards 4-7 (a TP1 fallback loads ~16 GB on card 0 only)
#   (b) server log carries per-rank init lines "SHIM_TP_RANK_INIT rank=N"
#       for all N in 0..3 — L-tp4 W2 adds this line; until it exists the
#       proof legitimately fails (no wall number for a fake-sharding run).
# Any proof failure -> exit non-zero (SHIMTP4_NOT_4RANK): bugfix class, the
# tool routes it downstream, never a ledger verdict.
# Sanity gate unchanged: 10 req, 0 errors, 1280 tok (probe rc + explicit
# re-check in the emit step). Emits (via the probe) the
# ##autohelix[shim_tp4_decode_ms_tok=<p50>] line + diag_* lines.
# LEG_TRACE=1 wraps the server in hcTracer -t api,stream (P3 vertex run).
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
QREPO=$W/InfiniTensorWorktree-qwen3-235b
IL=$QREPO/InfiniLM
MODEL=/private/zenghua/Qwen3-8B
PORT=${PORT:-8894}
WLOGDIR=$S/logs/shimtp4
mkdir -p "$WLOGDIR" "$S/profile"
TAG=$(date +%Y%m%d%H%M%S)
SLOG=$WLOGDIR/server_$TAG.log
PLOG=$WLOGDIR/probe_$TAG.json

# ---- clean-freeze convention (2026-12-14): resolved runtime config ---------
# triton rules: derived state is cache — per-launch-id, gitignored, regenerable.
# Evidence copies ride in results/runs/*.summary.json (config_sha join).
RID=$TAG
GENDIR=$S/generated/$RID
mkdir -p "$GENDIR" "$S/results/runs"
export RUNCONF_ID=$RID SLOG
/opt/conda/bin/python - "$GENDIR" "$RID" <<'PYEOF_RUNCONF'
import json, hashlib, os, sys
g, rid = sys.argv[1], sys.argv[2]
env = {k: v for k, v in os.environ.items()
       if k.startswith(("INFINITORCH_", "INFINILM_", "FF_"))}
W = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
code = {}
for rel in ("shim_engine.py", "vendored_vllm/vllm_compat_il.py",
            "vendored_vllm/vllm_qwen3_model_v3.py"):
    p = os.path.join(W, rel)
    code[rel] = hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
runconf = {"schema": "runconf-v1", "launch_id": rid, "env": env, "code_md5": code}
b = json.dumps(runconf, sort_keys=True, indent=1).encode()
with open(os.path.join(g, "runconf.json"), "wb") as fh: fh.write(b)
with open(os.path.join(g, "config.sha"), "w") as fh:
    fh.write(hashlib.sha256(b).hexdigest() + "\n")
print("runconf=" + os.path.join(g, "runconf.json"))
PYEOF_RUNCONF
# ---------------------------------------------------------------------------

source $W/env_v3.sh >/dev/null 2>&1 || true
export PYTHONPATH=$S:$S/tests:$IL/python:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$IL/python/infinicore/lib:$IL/python/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export HCCL_SOCKET_IFNAME=eth0
export INFINILM_SHIM_BACKEND=1
export INFINITORCH_SHIM_ROOT=$S
export INFINITORCH_M15_INSTANCE=vllm
export INFINITORCH_M15_E2=0
export CUDA_LAUNCH_BLOCKING=${INFINITORCH_M15_CUDA_LB:-0}  # FF-M2c: debug opt-in (measured arms run clean)
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True  # FF-M4b: graph-pool fragmentation headroom
export FF_DBG_LAYERS=${INFINITORCH_M15_DBG:-0}
export INFINITORCH_M15_TP_CAPTURE=${INFINITORCH_M15_TP_CAPTURE:-0}  # FF-M1b: default OFF until replay correctness lands
# Recipe C on the productive entry: the NI ledger is ARMED BY DEFAULT — the
# dense serving surface is complete, so the expected record is 0 rows; any
# row here is a real structured decline caught on the serving path (the
# M15 gates' "NI ledger 0 declines" discipline, now standing on this driver).
export INFINITORCH_NI_MODE=${INFINITORCH_NI_MODE:-strict}
export INFINITORCH_NI_LEDGER=${INFINITORCH_NI_LEDGER:-$WLOGDIR/ni_ledger_$TAG.jsonl}

collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0; local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
kill_tree () { local T; T=$(collect_tree "$1"); kill "$1" 2>/dev/null; sleep 3; kill -9 "$1" 2>/dev/null; for c in $T; do kill -9 "$c"; done; }

echo "== preflight $(date +%H:%M:%S)"
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null; pkill -9 -f spawn_main 2>/dev/null
sleep 5
BUSY=1
for i in $(seq 1 12); do
  if ! ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then BUSY=0; break; fi
  sleep 15
done
[ "$BUSY" = "0" ] || { echo "SHIMTP4_GPU_BUSY"; ht-smi | tail -14; exit 1; }
echo "preflight clean"

echo "== server up $(date +%H:%M:%S) tp=4 trace=${LEG_TRACE:-0}"
if [ "${LEG_TRACE:-0}" = "1" ]; then
  HCTRACER_BIN=/opt/hpcc-3.9.0/bin/hcTracer
  TRDIR=$S/tracer_out_shimtp4/$(date +%Y%m%d%H%M%S)
  mkdir -p "$TRDIR"
  ( cd "$TRDIR" && \
    nohup "$HCTRACER_BIN" -t api,stream --odname raw --name shim_tp4 \
      env $PY $IL/python/infinilm/server/inference_server.py \
      --model $MODEL --device mars --tp 4 --model-backend shim \
      --enable-paged-attn --cache-type paged \
      --num-blocks 128 --block-size 256 --max-batch-size 1 \
      --disable-prefix-caching --ignore-eos \
      --host 127.0.0.1 --port $PORT \
      > "$SLOG" 2>&1 & echo $! > "$TRDIR/server.pid" )
  SPID=$(cat "$TRDIR/server.pid")
  echo "$TRDIR" > "$WLOGDIR/trace_dir_$TAG"
  echo "trace dir: $TRDIR"
else
  nohup env $PY -u $IL/python/infinilm/server/inference_server.py \
      --model $MODEL --device mars --tp 4 --model-backend shim \
      --enable-paged-attn --cache-type paged \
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
  echo "SHIMTP4_SERVER_NOT_READY"; tail -30 "$SLOG" | cut -c1-300
  kill_tree $SPID; exit 1
fi
sleep 10

echo "== R-H' genuine-4-rank proofs $(date +%H:%M:%S)"
if ! /opt/conda/bin/python - "$SLOG" <<'PYEOF'
import re, subprocess, sys
slog = sys.argv[1]
# proof (a): per-card residency from ht-smi
smi = subprocess.run(["ht-smi"], capture_output=True, text=True).stdout
mem = {}
idx = None
for line in smi.splitlines():
    m = re.match(r"\|\s*([0-7])\s+Mars", line)
    if m:
        idx = int(m.group(1)); continue
    m = re.search(r"(\d+)/(\d+) MiB", line)
    if m and idx is not None:
        mem[idx] = int(m.group(1)); idx = None
missing = [i for i in range(8) if i not in mem]
if missing:
    print(f"SHIMTP4_NOT_4RANK ht-smi parse incomplete (cards missing: {missing}, parsed: {mem})"); sys.exit(1)
bad_low = [i for i in range(4) if mem.get(i, 0) < 3000]
bad_high = [i for i in range(4, 8) if mem.get(i, 0) >= 1000]
if bad_low or bad_high:
    print(f"SHIMTP4_NOT_4RANK residency proof failed: mem={mem} low_cards0_3={bad_low} dirty_cards4_7={bad_high}")
    sys.exit(1)
# proof (b): per-rank init lines in the server log
txt = open(slog, errors="replace").read()
ranks = sorted(set(int(r) for r in re.findall(r"SHIM_TP_RANK_INIT rank=([0-3])\b", txt)))
if ranks != [0, 1, 2, 3]:
    print(f"SHIMTP4_NOT_4RANK rank-init proof failed: found ranks={ranks} need [0,1,2,3] "
          f"(L-tp4 W2 must emit SHIM_TP_RANK_INIT rank=N per rank)")
    sys.exit(1)
print(f"proofs OK: mem(0-3)={[mem[i] for i in range(4)]} mem(4-7)={[mem[i] for i in range(4,8)]} ranks={ranks}")
PYEOF
then
  kill_tree $SPID; sleep 3; pkill -9 -f inference_server.py 2>/dev/null
  exit 1
fi

echo "== probe $(date +%H:%M:%S)"
LEG_PROBE_OUT=$PLOG $PY $S/tests/leg_stream_probe.py \
  --port $PORT --model qwen3-8b --leg shim_tp4 \
  --dataset ${INFINITORCH_M15_PROBE_DATASET:-/private/zenghua/evaldata/gsm8k200/default_test.jsonl} \
  --max-tokens ${INFINITORCH_M15_PROBE_MAXTOK:-128} \
  --limit ${INFINITORCH_M15_PROBE_LIMIT:-10} \
  --warmup ${INFINITORCH_M15_PROBE_WARMUP:-1}
RC=$?
kill_tree $SPID
sleep 3
pkill -9 -f inference_server.py 2>/dev/null
[ "$RC" = "0" ] || { echo "SHIMTP4_PROBE_FAIL rc=$RC"; exit 1; }

# ---- diag lines + shim-tp4-8b request doc refresh (single writer) --------
/opt/conda/bin/python - "$PLOG" <<'PYEOF'
import json, os, sys
plog = sys.argv[1]
W = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
d = json.load(open(plog))
# explicit sanity re-check (belt+braces over the probe's own rc gate)
ok = (d.get("requests") == 10 and d.get("errors") == 0
      and d.get("total_tokens") == d.get("expected_tokens") == 1280)
if not ok:
    print(f"SHIMTP4_SANITY_FAIL requests={d.get('requests')} errors={d.get('errors')} "
          f"tokens={d.get('total_tokens')}/{d.get('expected_tokens')}")
    sys.exit(1)
rows = d.get("rows", [])
dec = sorted(x["decode_ms_per_tok"] for x in rows if "error" not in x)
p90 = dec[min(len(dec)-1, int(round(0.9*(len(dec)-1))))] if dec else None
p50 = d["decode_ms_per_tok_p50"]
print(f"diag_decode_p90_ms={p90:.4f}" if p90 else "diag_decode_p90_ms=NA")
print("diag_tp=4")
print("diag_ranks_live=4")
print("diag_capture=" + str(1 if __import__("os").environ.get("INFINITORCH_M15_TP_CAPTURE", "0") == "1" else 0))
print("diag_kernel_bound=0")
print("diag_arm=fallback")
# NI ledger audit (Recipe C on the productive entry): 0 rows expected —
# the dense surface is complete. Diagnostic, never a gate.
_ni_rows = -1
try:
    with open(os.environ.get("INFINITORCH_NI_LEDGER", "")) as _fh:
        _ni_rows = sum(1 for _ln in _fh if _ln.strip())
except Exception:
    pass
print("diag_ni_rows=" + str(_ni_rows))

# profile/autohelix_request.json — campaign shim-tp4-8b; hypotheses carry the
# TP4 delta (H4 un-blocked, H7 new: dispatch duplication vs kernel shrink);
# statuses come from profile/m15_tp4_attribution.json when the P3 vertex ran.
attr = None
apath = os.path.join(W, "profile", "m15_tp4_attribution.json")
if os.path.exists(apath):
    try: attr = json.load(open(apath))
    except Exception: attr = None
HYP = [
 {"id":"H1","mechanism":"shim python/adapter overhead per rank — E1 consumption + from_blob bookkeeping per step","lever":"L-stitch","status":"needs-attribution","evidence_ms_per_tok":None},
 {"id":"H2","mechanism":"fallback eager attention dominates the decode step","lever":None,"status":"needs-attribution","evidence_ms_per_tok":None,"note":"diagnostic; fix = vendor rebuild (WD)"},
 {"id":"H3","mechanism":"pool-boundary copies + per-step output readback, per rank","lever":"L-appbatch / L-bridge","status":"needs-attribution","evidence_ms_per_tok":None},
 {"id":"H4","mechanism":"cross-rank sync/skew, barrier waits per step","lever":"L-ranksync","status":"needs-attribution","evidence_ms_per_tok":None,"note":"un-blocked by L-tp4; measurable only on a genuine 4-rank engine"},
 {"id":"H5","mechanism":"server scheduler pacing gaps per rank","lever":"L-sched","status":"needs-attribution","evidence_ms_per_tok":None},
 {"id":"H6","mechanism":"kernel-bound vs fallback at TP4","lever":None,"status":"needs-attribution","evidence_ms_per_tok":None,"note":"diagnostic; WD-gated (enum-crossing rebuild blocker on record)"},
 {"id":"H7","mechanism":"TP4 dispatch duplication — python op-dispatch x4 across ranks vs kernel/copy work /4; TP4 may start SLOWER than TP1 (TP1 server cost is op-dispatch-dominated, m15_pacing_split.json)","lever":"L-tp4","status":"needs-attribution","evidence_ms_per_tok":None,"note":"the L-tp4 outcome question; settled by the P3 vertex"},
]
if attr:
    for h in HYP:
        a = (attr.get("hypotheses") or {}).get(h["id"]) or {}
        if a: h["status"] = a.get("status", h["status"]); h["evidence_ms_per_tok"] = a.get("evidence_ms_per_tok")
doc = {
 "schema": "autohelix-request (shim-tp4-8b shim-leg-tp4 variant)",
 "campaign_id": "shim-tp4-8b",
 "stage": "tp4-shim (P1 gate; L-tp4 enabling lever per PLAN-M15b-SHIM-TP4-AUTOHELIX-LOOP-20261212.md)",
 "metric": {"name": "shim_tp4_decode_ms_tok", "value": p50,
            "semantics": "seam-hosted V instance (model_backend=shim), paged, "
                         "graphs-off, B=1, TP4 cards 0-3, fallback decode; 10 "
                         "sequential streaming requests, 128 tok, client-side "
                         "accounting; genuine-4-rank proofs passed"},
 "arm": "fallback", "kernel_bound": 0,
 "hypotheses": {h["id"]: h for h in HYP},
 "levers": [h["lever"] for h in HYP if h.get("lever") and str(h["status"]).startswith(("confirmed","needs"))],
 "top_path": (attr or {}).get("top_path"),
 "top_path_status": (attr or {}).get("top_path_status", "insufficient_evidence"),
 "attribution_source": (attr or {}).get("provenance", "none — P3 vertex pending (hcTracer api,stream, per-rank anchors)"),
 "baseline": {"values": {"native_paged_tp4_decode_ms_tok": 18.9542},
              "goal": {"metric": "shim_tp4_decode_ms_tok", "direction": "lower", "threshold": 20.85},
              "integrity": "089187658b30519052ce468e3d219d08b29033d967ecbb4e9f88970c1bc6289b"},
 "latency_json": plog,
 "ni_ledger": os.environ.get("INFINITORCH_NI_LEDGER"),
 "ni_rows": _ni_rows,
}
json.dump(doc, open(os.path.join(W, "profile", "autohelix_request.json"), "w"), indent=1)

# ---- clean-freeze convention (2026-12-14): verdict split -------------------
# summary -> results/runs/ (TRACKED); raw probe json stays in logs/ (IGNORED,
# evidence = freeze tarball). Ledger line appended per observe.
import time
rid = os.environ.get("RUNCONF_ID") or plog.rsplit("probe_", 1)[-1].replace(".json", "")
gdir = os.path.join(W, "generated", rid)
rc = {}
try: rc = json.load(open(os.path.join(gdir, "runconf.json")))
except Exception: pass
csha = None
try: csha = open(os.path.join(gdir, "config.sha")).read().strip()
except Exception: pass
summary = {"schema": "run-summary-v1", "run_id": rid,
           "metric": {"name": "shim_tp4_decode_ms_tok", "p50": p50, "p90": p90},
           "sanity": {"requests": d.get("requests"), "errors": d.get("errors"),
                      "tokens": d.get("total_tokens"),
                      "expected": d.get("expected_tokens"), "ok": bool(ok)},
           "diag": {"capture": os.environ.get("INFINITORCH_M15_TP_CAPTURE", "0"),
                    "cap_max": os.environ.get("INFINITORCH_M15_TP_CAP_MAX", ""),
                    "lazy": os.environ.get("INFINITORCH_M15_TP_LAZY", ""),
                    "sweep": os.environ.get("INFINITORCH_M15_TP_SWEEP", ""),
                    "generic": os.environ.get("INFINITORCH_M15_TP_GENERIC", "0"),
                    "tp": 4, "ranks_live": 4, "arm": "fallback", "kernel_bound": 0},
           "config_sha": csha, "code_md5": rc.get("code_md5"),
           "raw": {"probe_json": plog, "server_log": os.environ.get("SLOG", "")},
           "dumped_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
res_path = os.path.join(W, "results", "runs", rid + ".summary.json")
json.dump(summary, open(res_path, "w"), indent=1)
line = {"schema": "ledger-v1", "iter": None, "run_id": rid,
        "lever": os.environ.get("LEDGER_LEVER", "observe"), "verdict": "observe",
        "wall_ms_tok_p50": p50, "sanity_ok": bool(ok), "config_sha": csha,
        "code_md5": rc.get("code_md5"), "cmd": "bash tests/shim_tp4_observe.sh",
        "env": {k: os.environ.get(k, "") for k in
                ("INFINITORCH_M15_TP_CAPTURE", "INFINITORCH_M15_TP_CAP_MAX",
                 "INFINITORCH_M15_TP_LAZY", "INFINITORCH_M15_TP_SWEEP",
                 "INFINITORCH_M15_TP_GENERIC")},
        "evidence": {"probe_json": plog, "summary": res_path},
        "provenance": "tool-routed driver emit (results/ledger.jsonl auto-append)",
        "ts": summary["dumped_at"]}
with open(os.path.join(W, "results", "ledger.jsonl"), "a") as fh:
    fh.write(json.dumps(line, sort_keys=True) + "\n")
print("results_summary=" + res_path)
# ---------------------------------------------------------------------------
PYEOF
RC2=$?
[ "$RC2" = "0" ] || { echo "SHIMTP4_SANITY_FAIL rc=$RC2"; exit 1; }
echo "SHIMTP4_OBSERVE_DONE rc=0 $(date +%T)"
exit 0
