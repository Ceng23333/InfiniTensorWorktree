#!/bin/bash
set -u
# M14 GATE DRIVER — the captured_tp engine as an underlying engine of the
# infinitorch shim. Stages:
#   G-A/G-E declines + NI ledger   (J1, fast, no GPU)
#   G-B/G-C sharded loader + bind audit (J1, cards 4-7)
#   G-D R1 CP-shimming leg rerun  (J1 acceptance: engine.generate() ladder,
#                                  anchors = M11.1 served column +-8%)
#   G-F R2 InfiniLM-native leg rerun (production entry, cards 0-3, fid128
#                                  probe, client-side accounting; NOT compared
#                                  numerically against G-D's server-internal CP
#                                  numbers)
# Host tj-112. Measured phases are host-exclusive: preflight pkills stale
# servers + ht-smi tenant check, fail closed. 2026-12-12.
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
TAG=m14_cp_backend_gate_20261212
MDIR=$S/artifacts/m14/$TAG
LDIR=$S/logs/m14/$TAG
mkdir -p "$MDIR" "$LDIR"
PY=/opt/conda/bin/python
ISO=/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix

export PYTHONPATH=$S:${PYTHONPATH:-}
export QREPO=${QREPO:-$W/InfiniTensorWorktree-qwen3-235b}
source $W/env_v3.sh >/dev/null 2>&1
export PYTHONPATH=$S:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$QREPO/InfiniLM/python/infinicore/lib:$QREPO/InfiniLM/python/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native   # F-M9-8a: REQUIRED for BP paged
export HCCL_SOCKET_IFNAME=eth0
export MODEL_DIR=/private/zenghua/Qwen3-8B
export INFINITORCH_NI_LEDGER=$MDIR/m14_ni_ledger.jsonl
: > "$INFINITORCH_NI_LEDGER"
cd $S

echo "== preflight $(date +%H:%M:%S)"
pkill -9 -f m11_cp_tp4_server 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null
sleep 5
BUSY=1
for i in $(seq 1 12); do
  if ! ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then BUSY=0; break; fi
  sleep 15
done
[ "$BUSY" = "0" ] || { echo "M14_GPU_BUSY"; ht-smi | tail -14; exit 1; }
echo "preflight clean"

VERDICTS=""

# ================= G-A + G-E — declines + ledger (fast, no GPU) ============
echo "=== G-A/G-E declines + ledger $(date +%H:%M:%S) ==="
if $PY tests/m14_gate_engine.py declines "$MDIR/g_a_declines.json" 2>&1 | tee "$LDIR/g_a.log"; then
  VERDICTS="$VERDICTS GA=PASS"; GAE=0
else
  VERDICTS="$VERDICTS GA=FAIL"; GAE=1
fi

# ================= G-B + G-C — sharded loader + bind audit =================
echo "=== G-B/G-C sharded loader + bind audit $(date +%H:%M:%S) ==="
if $PY tests/m14_gate_engine.py bind "$MDIR/g_b_g_c_bind.json" 2>&1 | tee "$LDIR/g_bc.log"; then
  VERDICTS="$VERDICTS GBC=PASS"; GBC=0
else
  VERDICTS="$VERDICTS GBC=FAIL"; GBC=1
fi

# ================= G-D — R1 CP-shimming leg rerun (J1 acceptance) ===========
# engine.generate() over the 5-cell ladder; server-internal accounting
# (rank-0 decode-loop wall / nsteps); anchors M11.1 25.15/26.86/28.25/30.52/31.45.
echo "=== G-D engine ladder (cards 4-7) $(date +%H:%M:%S) ==="
if $PY tests/m14_gate_engine.py ladder "$MDIR/g_d_ladder.jsonl" "$MDIR/g_d_verdict.json" 2>&1 | tee "$LDIR/g_d.log"; then
  VERDICTS="$VERDICTS GD=PASS"; GD=0
else
  VERDICTS="$VERDICTS GD=FAIL"; GD=1
fi
touch logs/m14/M14_CP_PHASE_DONE

# ================= G-F — R2 InfiniLM-native leg rerun (cards 0-3) ===========
# Production entry inference_server.py, graph-on + tune4 envs, fid128 probe
# (client-side accounting). Verdict: p50 <= 28.99 x 1.10, 10/10, 0 errors,
# 1280 tok. Never compared numerically against G-D.
echo "=== G-F InfiniLM-native leg (cards 0-3) $(date +%H:%M:%S) ==="
export PYTHONPATH=$ISO
export LD_LIBRARY_PATH=$ISO/infinicore/lib:$ISO/infinilm/lib:\
$W/InfiniTensorWorktree-qwen3-235b/build/prefix/lib:\
/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null; sleep 3
# tune4 envs (M11: 27.03 ms/tok client-side anchor)
export INFINI_MAX_NUM_BATCHED_TOKENS=4096
export INFINI_LONG_PREFILL_THRESHOLD=2048
GFV=1
env $PY $ISO/infinilm/server/inference_server.py \
  --model /private/zenghua/Qwen3-8B --device mars --tp 4 \
  --enable-paged-attn --block-size 256 --num-blocks 512 \
  --max-new-tokens 128 --ignore-eos --enable-graph \
  --host 127.0.0.1 --port 8821 > "$LDIR/g_f_server.log" 2>&1 &
SPID=$!
READY=0; for i in $(seq 1 360); do
  curl -sf http://127.0.0.1:8821/health >/dev/null 2>&1 && { READY=1; break; }
  kill -0 $SPID 2>/dev/null || break; sleep 5; done
if [ "$READY" = "1" ]; then
  sleep 10
  LEG_PROBE_OUT=$MDIR/g_f_probe.json $PY tests/leg_stream_probe.py --port 8821 \
    --model qwen3-8b --leg BPprod_r2 --dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl \
    > "$LDIR/g_f_probe.log" 2>&1 && GFV=0
  tail -5 "$LDIR/g_f_probe.log"
else
  echo "G-F server NOT READY"; tail -30 "$LDIR/g_f_server.log" | cut -c1-400
fi
collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0; local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
TREE=$(collect_tree $SPID); kill $SPID 2>/dev/null; sleep 5; kill -9 $SPID 2>/dev/null; for c in $TREE; do kill -9 $c 2>/dev/null; done
pkill -9 -f inference_server.py 2>/dev/null; sleep 3

# G-F verdict vs the M11 A/B graph-on anchor (client-side accounting family)
if [ "$GFV" = "0" ]; then
  $PY - "$MDIR/g_f_probe.json" <<'PYEOF' && GFV=0 || GFV=1
import json, sys
d = json.load(open(sys.argv[1]))
anchor = 28.99   # M11 A/B graph-on (client-side streaming accounting)
p50 = d.get("decode_ms_per_tok_p50")
ok = bool(p50 and p50 <= anchor * 1.10 and d.get("requests") == 10
          and d.get("errors") == 0 and d.get("total_tokens") == 1280)
d["m14_gate"] = {"ok": ok, "anchor_graph_on": anchor, "band_max": round(anchor * 1.10, 2),
                 "accounting": "client-side streaming (never compared vs G-D server-internal)",
                 "verdict": "PASS" if ok else "FAIL"}
json.dump(d, open(sys.argv[1], "w"), indent=1)
print(f"G-F: probe p50={p50} band<={round(anchor*1.10,2)} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PYEOF
else
  echo '{"leg":"BPprod_r2","verdict":"FAIL","reason":"probe not run/failed"}' > "$MDIR/g_f_probe.json"
fi
touch logs/m14/M14_BPPROD_ON_DEMAND_DONE

# ================= verdict =====================================================================
echo "verdicts: $VERDICTS GF=$GFV"
GFF=$([ "$GFV" = "0" ] && echo PASS || echo FAIL)
if [ "$GAE" = "0" ] && [ "$GBC" = "0" ] && [ "$GD" = "0" ] && [ "$GFV" = "0" ]; then
  echo "{\"g_a_declines\":\"PASS\",\"g_e_ledger\":\"PASS\",\"g_b_sharded_loader\":\"PASS\",\"g_c_bind_audit\":\"PASS\",\"g_d_shimming_ladder\":\"PASS\",\"g_f_native_leg\":\"PASS\",\"verdict\":\"PASS\"}" > "$MDIR/gate_result.json"
  echo "M14_CP_BACKEND_GATE_DONE rc=0 $(date +%T)"; exit 0
else
  echo "{\"g_a_g_e\":\"$([ $GAE = 0 ] && echo PASS || echo FAIL)\",\"g_b_g_c\":\"$([ $GBC = 0 ] && echo PASS || echo FAIL)\",\"g_d\":\"$([ $GD = 0 ] && echo PASS || echo FAIL)\",\"g_f\":\"$GFF\",\"verdict\":\"FAIL\"}" > "$MDIR/gate_result.json"
  echo "M14_CP_BACKEND_GATE_FAILED rc=1"; exit 1
fi
