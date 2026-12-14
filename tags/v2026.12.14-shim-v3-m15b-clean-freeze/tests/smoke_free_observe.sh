#!/bin/bash
set -u
set -o pipefail
# smoke_free_observe.sh — MINIMAL clean-freeze smoke on FREE cards 4-7
# (operator directive 2026-12-14: smoke on free gpu rather than waiting).
# Runs IN PARALLEL with the GG ladder (cards 0-3): no global pkill, port 8895,
# shadow shim root (card-offset knob), proofs adapted to cards 4-7.
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
QREPO=$W/InfiniTensorWorktree-qwen3-235b
IL=$QREPO/InfiniLM
SHADOW=$W/shim-v3-free4
MODEL=/private/zenghua/Qwen3-8B
PORT=8895
OFFSET=4
WLOGDIR=$S/logs/smoke_free4
mkdir -p "$WLOGDIR" "$S/results/runs" "$S/generated"
TAG=$(date +%Y%m%d%H%M%S)
RID=smokefree4-$TAG
SLOG=$WLOGDIR/server_$TAG.log
PLOG=$WLOGDIR/probe_$TAG.json

source $W/env_v3.sh >/dev/null 2>&1 || true
export PYTHONPATH=$S:$S/tests:$IL/python:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$IL/python/infinicore/lib:$IL/python/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export HCCL_SOCKET_IFNAME=eth0
export INFINILM_SHIM_BACKEND=1
export INFINITORCH_SHIM_ROOT=$SHADOW          # shadow: card-offset knob only
export INFINITORCH_TP_CARD_OFFSET=$OFFSET
export INFINITORCH_M15_INSTANCE=vllm
export INFINITORCH_M15_E2=0
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export INFINITORCH_M15_TP_CAPTURE=1
export INFINITORCH_M15_TP_CAP_MAX=128
export INFINITORCH_M15_TP_LAZY=1
export INFINITORCH_M15_TP_SWEEP=16
export INFINITORCH_NI_MODE=${INFINITORCH_NI_MODE:-strict}
export INFINITORCH_NI_LEDGER=$WLOGDIR/ni_ledger_$TAG.jsonl

collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0; local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
kill_tree () { local T; T=$(collect_tree "$1"); kill "$1" 2>/dev/null; sleep 3; kill -9 "$1" 2>/dev/null; for c in $T; do kill -9 "$c"; done; }

# ---- runconf (clean-freeze convention) — records shadow delta honestly ----
GENDIR=$S/generated/$RID
mkdir -p "$GENDIR"
export RUNCONF_ID=$RID SLOG
/opt/conda/bin/python - "$GENDIR" "$RID" "$SHADOW" <<'PYEOF_RUNCONF'
import json, hashlib, os, sys
g, rid, shadow = sys.argv[1], sys.argv[2], sys.argv[3]
env = {k: v for k, v in os.environ.items()
       if k.startswith(("INFINITORCH_", "INFINILM_", "FF_"))}
W = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
code = {"shim_engine.py": md5(os.path.join(W, "shim_engine.py")),
        "vendored_vllm/vllm_compat_il.py": md5(os.path.join(W, "vendored_vllm/vllm_compat_il.py")),
        "vendored_vllm/vllm_qwen3_model_v3.py": md5(os.path.join(W, "vendored_vllm/vllm_qwen3_model_v3.py")),
        "shadow/shim_engine.py": md5(os.path.join(shadow, "shim_engine.py")),
        "shadow_note": "shadow = real tree + card-offset knob (INFINITORCH_TP_CARD_OFFSET=4); diff = 3 devices sites + knob"}
runconf = {"schema": "runconf-v1", "launch_id": rid, "env": env, "code_md5": code}
b = json.dumps(runconf, sort_keys=True, indent=1).encode()
open(os.path.join(g, "runconf.json"), "wb").write(b)
open(os.path.join(g, "config.sha"), "w").write(hashlib.sha256(b).hexdigest() + "\n")
print("runconf=" + os.path.join(g, "runconf.json"))
PYEOF_RUNCONF

echo "== preflight (cards 4-7 only; NO global pkill — GG owns 0-3) $(date +%H:%M:%S)"
/opt/conda/bin/python - <<'PYEOF'
import re, subprocess, sys
smi = subprocess.run(["ht-smi"], capture_output=True, text=True).stdout
mem = {}; idx = None
for line in smi.splitlines():
    m = re.match(r"\|\s*([0-7])\s+Mars", line)
    if m: idx = int(m.group(1)); continue
    m = re.search(r"(\d+)/(\d+) MiB", line)
    if m and idx is not None: mem[idx] = int(m.group(1)); idx = None
bad = [i for i in range(4, 8) if mem.get(i, 99999) >= 1000]
if bad: print(f"SMOKEFREE_BUSY cards4_7={ {i: mem.get(i) for i in range(4,8)} }"); sys.exit(1)
print(f"preflight ok: cards4_7={[mem.get(i) for i in range(4,8)]} MiB")
PYEOF
[ $? = 0 ] || { echo "SMOKEFREE_BUSY"; exit 1; }

echo "== server up on cards 4-7 (offset=$OFFSET) port=$PORT $(date +%H:%M:%S)"
nohup env $PY -u $IL/python/infinilm/server/inference_server.py \
    --model $MODEL --device mars --tp 4 --model-backend shim \
    --enable-paged-attn --cache-type paged \
    --num-blocks 128 --block-size 256 --max-batch-size 1 \
    --disable-prefix-caching --ignore-eos \
    --host 127.0.0.1 --port $PORT \
    > "$SLOG" 2>&1 &
SPID=$!

READY=0
for i in $(seq 1 240); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { READY=1; break; }
  kill -0 $SPID 2>/dev/null || break; sleep 5
done
if [ "$READY" != "1" ]; then
  echo "SMOKEFREE_SERVER_NOT_READY"; tail -30 "$SLOG" | cut -c1-300
  kill_tree $SPID; exit 1
fi
sleep 10

echo "== R-H' variant proofs: 4 ranks on cards 4-7 $(date +%H:%M:%S)"
if ! /opt/conda/bin/python - "$SLOG" <<'PYEOF'
import re, subprocess, sys
slog = sys.argv[1]
smi = subprocess.run(["ht-smi"], capture_output=True, text=True).stdout
mem = {}; idx = None
for line in smi.splitlines():
    m = re.match(r"\|\s*([0-7])\s+Mars", line)
    if m: idx = int(m.group(1)); continue
    m = re.search(r"(\d+)/(\d+) MiB", line)
    if m and idx is not None: mem[idx] = int(m.group(1)); idx = None
bad_low = [i for i in range(4, 8) if mem.get(i, 0) < 3000]
if bad_low: print(f"SMOKEFREE_NOT_4RANK residency failed: cards4_7={mem}"); sys.exit(1)
txt = open(slog, errors="replace").read()
ranks = sorted(set(int(r) for r in re.findall(r"SHIM_TP_RANK_INIT rank=([0-3])\b", txt)))
cards = sorted(set(int(c) for c in re.findall(r"card=mars:([0-7])\b", txt)))
if ranks != [0, 1, 2, 3] or cards != [4, 5, 6, 7]:
    print(f"SMOKEFREE_NOT_4RANK rank/card proof failed: ranks={ranks} cards={cards}"); sys.exit(1)
print(f"proofs OK: ranks={ranks} cards={cards} mem(4-7)={[mem[i] for i in range(4,8)]}")
PYEOF
then
  kill_tree $SPID; sleep 3
  exit 1
fi

echo "== probe $(date +%H:%M:%S)"
LEG_PROBE_OUT=$PLOG $PY $S/tests/leg_stream_probe.py \
  --port $PORT --model qwen3-8b --leg shim_tp4 \
  --dataset ${INFINITORCH_M15_PROBE_DATASET:-/private/zenghua/evaldata/gsm8k200/default_test.jsonl} \
  --max-tokens ${INFINITORCH_M15_PROBE_MAXTOK:-128} \
  --limit 10 \
  --warmup 1
RC=$?
kill_tree $SPID
sleep 3
[ "$RC" = "0" ] || { echo "SMOKEFREE_PROBE_FAIL rc=$RC"; exit 1; }

# ---- sanity + emit (verdict split; same schema as the driver) --------------
/opt/conda/bin/python - "$PLOG" <<'PYEOF'
import json, os, sys, time
plog = sys.argv[1]
W = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
d = json.load(open(plog))
ok = (d.get("requests") == 10 and d.get("errors") == 0
      and d.get("total_tokens") == d.get("expected_tokens") == 1280)
if not ok:
    print(f"SMOKEFREE_SANITY_FAIL requests={d.get('requests')} errors={d.get('errors')} "
          f"tokens={d.get('total_tokens')}/{d.get('expected_tokens')}")
    sys.exit(1)
rows = d.get("rows", [])
dec = sorted(x["decode_ms_per_tok"] for x in rows if "error" not in x)
p90 = dec[min(len(dec)-1, int(round(0.9*(len(dec)-1))))] if dec else None
p50 = d["decode_ms_per_tok_p50"]
print(f"diag_decode_p90_ms={p90:.4f}" if p90 else "diag_decode_p90_ms=NA")
print("diag_capture=1"); print("diag_cards=4-7"); print("diag_ranks_live=4")
rid = os.environ.get("RUNCONF_ID")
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
                      "expected": d.get("expected_tokens"), "ok": True},
           "diag": {"capture": "1", "cap_max": "128", "lazy": "1", "sweep": "16",
                    "generic": "0", "tp": 4, "ranks_live": 4, "arm": "fallback",
                    "kernel_bound": 0, "card_offset": 4, "cards": "4-7",
                    "mode": "minimal smoke on free cards (operator directive)"},
           "config_sha": csha, "code_md5": rc.get("code_md5"),
           "raw": {"probe_json": plog, "server_log": os.environ.get("SLOG", "")},
           "dumped_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
res_path = os.path.join(W, "results", "runs", rid + ".summary.json")
json.dump(summary, open(res_path, "w"), indent=1)
line = {"schema": "ledger-v1", "iter": None, "run_id": rid,
        "lever": "clean-freeze-smoke-free4", "verdict": "smoke_minimal_pass",
        "wall_ms_tok_p50": p50, "sanity_ok": True, "config_sha": csha,
        "code_md5": rc.get("code_md5"), "cmd": "bash smoke_free (shadow root, cards 4-7, port 8895)",
        "evidence": {"probe_json": plog, "summary": res_path},
        "provenance": "tool-routed minimal smoke (parallel-safe vs GG ladder)",
        "ts": summary["dumped_at"]}
with open(os.path.join(W, "results", "ledger.jsonl"), "a") as fh:
    fh.write(json.dumps(line, sort_keys=True) + "\n")
print("results_summary=" + res_path)
PYEOF
RC2=$?
[ "$RC2" = "0" ] || { echo "SMOKEFREE_SANITY_FAIL rc=$RC2"; exit 1; }
echo "SMOKEFREE_DONE rc=0 $(date +%T)"
exit 0
