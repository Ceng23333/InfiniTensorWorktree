#!/bin/bash
set -u
set -o pipefail
# gg_ladder_observe.sh — GG-M3 ladder cell observe (one server cycle).
# Clone of tests/shim_tp4_observe.sh (the FF-M4-era P1 driver) with:
#   * GEN_DATASET / GEN_OUT cell env (probe --dataset/--max-tokens)
#   * OUT-aware sanity (10 req, 0 err, total == expected == 10*OUT)
#   * leg gg_shim_tp4, logs/gg_ladder/, artifacts/gg/ladder_<date>/rows.jsonl
# Arms are env-selected as before: GENERIC=1 CAPTURE=1 (GG-M2 generic),
# CAPTURE=1 alone (per-position rollback arm), CAPTURE=0 (eager control).
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
QREPO=$W/InfiniTensorWorktree-qwen3-235b
IL=$QREPO/InfiniLM
MODEL=/private/zenghua/Qwen3-8B
PORT=${PORT:-8894}
GEN_OUT=${GEN_OUT:-128}
GEN_DATASET=${GEN_DATASET:-/private/zenghua/evaldata/gsm8k200/default_test.jsonl}
GEN_IN_TAG=${GEN_IN_TAG:-128}
GEN_OBS=${GEN_OBS:-1}
LDATE=${LDATE:-20261214}
WLOGDIR=$S/logs/gg_ladder
ADIR=$S/artifacts/gg/ladder_$LDATE
mkdir -p "$WLOGDIR" "$ADIR" "$S/profile"
TAG=$(date +%Y%m%d%H%M%S)
SLOG=$WLOGDIR/server_${GEN_IN_TAG}in_${GEN_OUT}out_${GEN_OBS}_$TAG.log
PLOG=$WLOGDIR/probe_${GEN_IN_TAG}in_${GEN_OUT}out_${GEN_OBS}_$TAG.json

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
export CUDA_LAUNCH_BLOCKING=${INFINITORCH_M15_CUDA_LB:-0}
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export FF_DBG_LAYERS=${INFINITORCH_M15_DBG:-0}
export INFINITORCH_M15_TP_CAPTURE=${INFINITORCH_M15_TP_CAPTURE:-0}
export INFINITORCH_M15_TP_GENERIC=${INFINITORCH_M15_TP_GENERIC:-0}

collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0; local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
kill_tree () { local T; T=$(collect_tree "$1"); kill "$1" 2>/dev/null; sleep 3; kill -9 "$1" 2>/dev/null; for c in $T; do kill -9 "$c"; done; }

echo "== preflight $(date +%H:%M:%S) cell=${GEN_IN_TAG}in_${GEN_OUT}out obs=$GEN_OBS generic=${INFINITORCH_M15_TP_GENERIC}"
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null; pkill -9 -f spawn_main 2>/dev/null
sleep 5
BUSY=1
for i in $(seq 1 12); do
  if ! ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then BUSY=0; break; fi
  sleep 15
done
[ "$BUSY" = "0" ] || { echo "GGGPU_BUSY"; ht-smi | tail -14; exit 1; }
echo "preflight clean"

echo "== server up $(date +%H:%M:%S) tp=4"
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
  echo "GG_SERVER_NOT_READY"; tail -30 "$SLOG" | cut -c1-300
  kill_tree $SPID; exit 1
fi
sleep 10

echo "== R-H' genuine-4-rank proofs $(date +%H:%M:%S)"
if ! /opt/conda/bin/python - "$SLOG" <<'PYEOF'
import re, subprocess, sys
slog = sys.argv[1]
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
    print(f"GG_NOT_4RANK ht-smi parse incomplete (cards missing: {missing})"); sys.exit(1)
bad_low = [i for i in range(4) if mem.get(i, 0) < 3000]
bad_high = [i for i in range(4, 8) if mem.get(i, 0) >= 1000]
if bad_low or bad_high:
    print(f"GG_NOT_4RANK residency proof failed: mem={mem}"); sys.exit(1)
txt = open(slog, errors="replace").read()
ranks = sorted(set(int(r) for r in re.findall(r"SHIM_TP_RANK_INIT rank=([0-3])\b", txt)))
if ranks != [0, 1, 2, 3]:
    print(f"GG_NOT_4RANK rank-init proof failed: found ranks={ranks}"); sys.exit(1)
print(f"proofs OK: mem(0-3)={[mem[i] for i in range(4)]} ranks={ranks}")
PYEOF
then
  kill_tree $SPID; sleep 3; pkill -9 -f inference_server.py 2>/dev/null
  exit 1
fi

echo "== probe $(date +%H:%M:%S) dataset=$GEN_DATASET out=$GEN_OUT"
LEG_PROBE_OUT=$PLOG $PY $S/tests/leg_stream_probe.py \
  --port $PORT --model qwen3-8b --leg gg_shim_tp4 \
  --dataset "$GEN_DATASET" \
  --max-tokens "$GEN_OUT" \
  --limit 10 \
  --warmup 1
RC=$?
kill_tree $SPID
sleep 3
pkill -9 -f inference_server.py 2>/dev/null
[ "$RC" = "0" ] || { echo "GG_PROBE_FAIL rc=$RC"; exit 1; }

# ---- OUT-aware sanity re-check + jsonl row + autohelix line ---------------
/opt/conda/bin/python - "$PLOG" "$ADIR/rows.jsonl" "$GEN_IN_TAG" "$GEN_OUT" "$GEN_OBS" <<'PYEOF'
import json, os, re, sys
plog, res, cin, cout, obs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
W = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
d = json.load(open(plog))
expect = 10 * int(cout)
ok = (d.get("requests") == 10 and d.get("errors") == 0
      and d.get("total_tokens") == d.get("expected_tokens") == expect)
if not ok:
    print(f"GG_SANITY_FAIL requests={d.get('requests')} errors={d.get('errors')} "
          f"tokens={d.get('total_tokens')}/{d.get('expected_tokens')}/{expect}")
    sys.exit(1)
rows = d.get("rows", [])
dec = sorted(x["decode_ms_per_tok"] for x in rows if "error" not in x)
p90 = dec[min(len(dec)-1, int(round(0.9*(len(dec)-1))))] if dec else None
p50 = d["decode_ms_per_tok_p50"]
print(f"diag_cell={cin}in_{cout}out obs={obs}")
print(f"diag_decode_p90_ms={p90:.4f}" if p90 else "diag_decode_p90_ms=NA")
print("diag_tp=4"); print("diag_ranks_live=4")
print("diag_capture=" + str(1 if os.environ.get("INFINITORCH_M15_TP_CAPTURE", "0") == "1" else 0))
print("diag_generic=" + os.environ.get("INFINITORCH_M15_TP_GENERIC", "0"))
print("diag_kernel_bound=0"); print("diag_arm=fallback")
# hot-path purity from the server log: 0 capture/lazy lines in traffic
logs = sorted([f for f in os.listdir(os.path.join(W, "logs/gg_ladder"))
               if f.startswith(f"server_{cin}in_{cout}out_{obs}_")],
              reverse=True)
ncap = nlazy = ngen = -1
if logs:
    txt = open(os.path.join(W, "logs/gg_ladder", logs[0]), errors="replace").read()
    ncap = len(re.findall(r"capture BEGIN", txt))
    nlazy = len(re.findall(r"lazy capture", txt))
    ngen = len(re.findall(r"branch=generic", txt))
row = {"cell_in": int(cin), "cell_out": int(cout), "observe": int(obs),
       "generic": os.environ.get("INFINITORCH_M15_TP_GENERIC", "0"),
       "capture": os.environ.get("INFINITORCH_M15_TP_CAPTURE", "0"),
       "p50": p50, "p90": p90, "requests": d.get("requests"),
       "errors": d.get("errors"), "tokens": d.get("total_tokens"),
       "sanity_ok": True, "captures_in_traffic": ncap,
       "lazy_in_traffic": nlazy, "generic_steps": ngen,
       "probe_json": plog,
       "server_log": os.path.join(W, "logs/gg_ladder", logs[0]) if logs else None}
open(res, "a").write(json.dumps(row) + "\n")
print("##autohelix[gg_shim_tp4_decode_ms_tok=%.4f]" % p50)
PYEOF
RC2=$?
[ "$RC2" = "0" ] || { echo "GG_SANITY_FAIL rc=$RC2"; exit 1; }
echo "GG_LADDER_OBSERVE_DONE rc=0 cell=${GEN_IN_TAG}in_${GEN_OUT}out obs=$GEN_OBS $(date +%T)"
exit 0
