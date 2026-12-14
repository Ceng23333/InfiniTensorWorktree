#!/bin/bash
set -u
set -o pipefail
# M15 G-R — campaign rerun on the exposure-bearing build:
#   R1' captured_tp leg (cards 4-7): declines + bind + fid128 cell
#       (in-band vs the M11.1 anchor 25.15 +-8%, votes/parity, 0 lazy builds)
#   R2' native production entry on THIS runtime (cards 0-3, TP4 graph-on
#       + tune4): fid128 probe p50 <= 28.99 x 1.10
# Sequenced, never concurrent; markers per plan. 2026-12-12.
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
TAG=m15_gr_20261212
MDIR=$S/artifacts/m15/$TAG
LDIR=$S/logs/m15/$TAG
mkdir -p "$MDIR" "$LDIR"
PY=/opt/conda/bin/python
QREPO=$W/InfiniTensorWorktree-qwen3-235b
IL=$QREPO/InfiniLM
ISO=/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix
MODEL=/private/zenghua/Qwen3-8B
PORT=8892

collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0; local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
kill_tree () { local T; T=$(collect_tree "$1"); kill "$1" 2>/dev/null; sleep 3; kill -9 "$1" 2>/dev/null; for c in $T; do kill -9 "$c" 2>/dev/null; done; }

echo "== preflight $(date +%H:%M:%S)"
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null
pkill -9 -f m11_cp_tp4_server 2>/dev/null
sleep 5
BUSY=1
for i in $(seq 1 12); do
  if ! ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then BUSY=0; break; fi
  sleep 15
done
[ "$BUSY" = "0" ] || { echo "M15_GPU_BUSY"; ht-smi | tail -14; exit 1; }
echo "preflight clean"

source $W/env_v3.sh >/dev/null 2>&1 || true
export PYTHONPATH=$S:$S/tests:$IL/python:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$IL/python/infinicore/lib:$IL/python/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native
export HCCL_SOCKET_IFNAME=eth0
export MODEL_DIR=$MODEL
export INFINITORCH_NI_LEDGER=$MDIR/m15_ni_ledger.jsonl
: > "$INFINITORCH_NI_LEDGER"

# ================= R1' captured_tp leg (cards 4-7) ==========================
echo "== R1' declines $(date +%H:%M:%S)"
if $PY tests/m14_gate_engine.py declines "$MDIR/r1_declines.json" 2>&1 | tee "$LDIR/r1_declines.log"; then R1D=0; else R1D=1; fi
echo "== R1' bind $(date +%H:%M:%S)"
if $PY tests/m14_gate_engine.py bind "$MDIR/r1_bind.json" 2>&1 | tee "$LDIR/r1_bind.log"; then R1B=0; else R1B=1; fi
echo "== R1' fid128 ladder cell $(date +%H:%M:%S)"
if $PY tests/m14_gate_engine.py ladder "$MDIR/r1_rows.jsonl" "$MDIR/r1_verdict.json" "fid128" 2>&1 | tee "$LDIR/r1_ladder.log"; then R1L=0; else R1L=1; fi
touch logs/m15/M15_CPRERUN_DONE
pkill -9 -f m11_cp_tp4_server 2>/dev/null; sleep 5

# ================= R2' native production entry (cards 0-3) ==================
echo "== R2' native server up on THIS runtime $(date +%H:%M:%S)"
export INFINI_MAX_NUM_BATCHED_TOKENS=4096
export INFINI_LONG_PREFILL_THRESHOLD=2048
pkill -9 -f inference_server.py 2>/dev/null; sleep 3
nohup env $PY $IL/python/infinilm/server/inference_server.py \
  --model $MODEL --device mars --tp 4 --enable-paged-attn \
  --block-size 256 --num-blocks 512 --max-new-tokens 128 --ignore-eos \
  --host 127.0.0.1 --port $PORT > "$LDIR/r2_server.log" 2>&1 &
SPID=$!
READY=0
for i in $(seq 1 360); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { READY=1; break; }
  kill -0 $SPID 2>/dev/null || break; sleep 5
done
R2V=1
if [ "$READY" = "1" ]; then
  sleep 10
  LEG_PROBE_OUT=$MDIR/r2_probe.json $PY tests/leg_stream_probe.py \
    --port $PORT --model qwen3-8b --leg R2_native_m15 \
    --dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl \
    > "$LDIR/r2_probe.log" 2>&1
  tail -5 "$LDIR/r2_probe.log"
  if $PY tests/m15_r2_check.py "$MDIR/r2_probe.json" 2>&1 | tee "$LDIR/r2_check.log"; then R2V=0; fi
else
  echo "R2' server NOT READY"; tail -30 "$LDIR/r2_server.log" | cut -c1-300
fi
TREE=$(collect_tree $SPID); kill $SPID 2>/dev/null; sleep 5; kill -9 $SPID 2>/dev/null; for c in $TREE; do kill -9 "$c" 2>/dev/null; done
pkill -9 -f inference_server.py 2>/dev/null
touch logs/m15/M15_NATIVERUN_DONE

# ================= verdict ===================================================
echo "verdict: R1D=$R1D R1B=$R1B R1L=$R1L R2V=$R2V"
if [ "$R1D" = "0" ] && [ "$R1B" = "0" ] && [ "$R1L" = "0" ] && [ "$R2V" = "0" ]; then
  printf '{"g_r":"PASS","r1_declines":"PASS","r1_bind":"PASS","r1_fid128":"PASS","r2_native":"PASS"}\n' \
    > "$MDIR/g_r.json"
  echo "M15_GR_DONE rc=0 $(date +%T)"; exit 0
else
  printf '{"g_r":"FAIL","r1_declines":"%s","r1_bind":"%s","r1_fid128":"%s","r2_native":"%s"}\n' \
    "$([ "$R1D" = 0 ] && echo PASS || echo FAIL)" \
    "$([ "$R1B" = 0 ] && echo PASS || echo FAIL)" \
    "$([ "$R1L" = 0 ] && echo PASS || echo FAIL)" \
    "$([ "$R2V" = 0 ] && echo PASS || echo FAIL)" > "$MDIR/g_r.json"
  echo "M15_GR_FAILED rc=1"; exit 1
fi
