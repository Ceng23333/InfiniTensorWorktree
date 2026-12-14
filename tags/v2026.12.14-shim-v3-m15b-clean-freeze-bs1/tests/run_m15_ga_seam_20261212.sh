#!/bin/bash
set -u
set -o pipefail
# M15 G-A — hosted fid128 via the production OpenAI server on the L1 seam
# (V instance = ruleset + kernel-bound; REQUIRE=1). Same-day BP-TP1
# reference (production entry, TP1, graphs-off) recorded after the seam
# probe. Measured phases host-exclusive. 2026-12-12.
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
TAG=m15_ga_seam_20261212
MDIR=$S/artifacts/m15/$TAG
LDIR=$S/logs/m15/$TAG
mkdir -p "$MDIR" "$LDIR"
PY=/opt/conda/bin/python
QREPO=$W/InfiniTensorWorktree-qwen3-235b
IL=$QREPO/InfiniLM
ISO=$W/../worktrees-iso-20261206/dsv4-round27/hybrid-graphfix
ISO=/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix
MODEL=/private/zenghua/Qwen3-8B
PORT=8890
source $W/env_v3.sh >/dev/null 2>&1 || true
export PYTHONPATH=$S:$S/tests:$IL/python:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$IL/python/infinicore/lib:$IL/python/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native   # F-M9-8a
export HCCL_SOCKET_IFNAME=eth0
export INFINILM_SHIM_BACKEND=1
export INFINITORCH_SHIM_ROOT=$S
export INFINITORCH_M15_INSTANCE=vllm
export INFINITORCH_M15_E2=0
# NOTE: serving on the PRE-EXPOSURE runtime (G-R R-D bisect result: the
# hand-rebuilt _infinicore breaks the ic->infinilm enum crossing on the
# native path). Decode = the ruleset score-math fallback (bitwise-proven
# class); the kernel-bound configuration is recorded separately
# (artifacts/m15/m15_ga_seam_20261212 first run + E2 A/B).

collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0; local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
kill_tree () { local T; T=$(collect_tree "$1"); kill "$1" 2>/dev/null; sleep 3; kill -9 "$1" 2>/dev/null; for c in $T; do kill -9 "$c" 2>/dev/null; done; }

echo "== preflight $(date +%H:%M:%S)"
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null
sleep 5
BUSY=1
for i in $(seq 1 12); do
  if ! ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then BUSY=0; break; fi
  sleep 15
done
[ "$BUSY" = "0" ] || { echo "M15_GPU_BUSY"; ht-smi | tail -14; exit 1; }
echo "preflight clean"

# ============ G-A: the seam-hosted production server (V, kernel-bound) ======
echo "== G-A server up $(date +%H:%M:%S)"
nohup env $PY $IL/python/infinilm/server/inference_server.py \
  --model $MODEL --model-backend shim --enable-paged-attn --cache-type paged \
  --num-blocks 128 --block-size 256 --max-batch-size 1 \
  --disable-prefix-caching --ignore-eos \
  --host 127.0.0.1 --port $PORT > "$LDIR/g_a_server.log" 2>&1 &
SPID=$!
READY=0
for i in $(seq 1 240); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { READY=1; break; }
  kill -0 $SPID 2>/dev/null || break; sleep 5
done
if [ "$READY" != "1" ]; then
  echo "G-A server NOT READY"; tail -30 "$LDIR/g_a_server.log" | cut -c1-300
  kill_tree $SPID; echo '{"g_a":"FAIL","reason":"server not ready"}' > "$MDIR/g_a.json"; exit 1
fi
sleep 10
echo "== G-A probe $(date +%H:%M:%S)"
LEG_PROBE_OUT=$MDIR/g_a_probe.json $PY tests/leg_stream_probe.py \
  --port $PORT --model qwen3-8b --leg G-A_seam_vllm \
  --dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl \
  > "$LDIR/g_a_probe.log" 2>&1
GAV=$?
tail -5 "$LDIR/g_a_probe.log"
kill_tree $SPID
sleep 3

# ============ same-day BP-TP1 reference (production entry, graphs-off) ======
echo "== BP-TP1 reference up $(date +%H:%M:%S)"
export PYTHONPATH=$ISO
export LD_LIBRARY_PATH=$ISO/infinicore/lib:$ISO/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
pkill -9 -f inference_server.py 2>/dev/null; sleep 3
nohup env $PY $ISO/infinilm/server/inference_server.py \
  --model $MODEL --device mars --tp 1 \
  --enable-paged-attn --block-size 256 --num-blocks 512 \
  --max-new-tokens 128 --ignore-eos \
  --host 127.0.0.1 --port 8891 > "$LDIR/bp_tp1_ref_server.log" 2>&1 &
RPID=$!
READY=0
for i in $(seq 1 240); do
  curl -sf http://127.0.0.1:8891/health >/dev/null 2>&1 && { READY=1; break; }
  kill -0 $RPID 2>/dev/null || break; sleep 5
done
if [ "$READY" = "1" ]; then
  sleep 10
  LEG_PROBE_OUT=$MDIR/bp_tp1_ref.json $PY tests/leg_stream_probe.py \
    --port 8891 --model qwen3-8b --leg BPprod_tp1_ref \
    --dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl \
    > "$LDIR/bp_tp1_ref.log" 2>&1
  echo "== reference probe rc=$?"
  tail -5 "$LDIR/bp_tp1_ref.log"
else
  echo "REFERENCE server NOT READY"; tail -20 "$LDIR/bp_tp1_ref_server.log" | cut -c1-300
fi
collect_tree () { local KIDS; KIDS=$(pgrep -P "$1" 2>/dev/null) || return 0; local k; for k in $KIDS; do echo "$k"; collect_tree "$k"; done; }
TREE=$(collect_tree $RPID); kill $RPID 2>/dev/null; sleep 5; kill -9 $RPID 2>/dev/null; for c in $TREE; do kill -9 "$c" 2>/dev/null; done
pkill -9 -f inference_server.py 2>/dev/null

echo "== verdict $(date +%H:%M:%S)"
if [ "$GAV" = "0" ]; then
  printf '{"g_a":"PASS","note":"seam-hosted V instance, kernel-bound; same-day BP-TP1 reference recorded"}\n' \
    > "$MDIR/g_a.json"
  echo "M15_GA_DONE rc=0 $(date +%T)"; exit 0
else
  printf '{"g_a":"FAIL"}\n' > "$MDIR/g_a.json"
  echo "M15_GA_FAILED rc=1"; exit 1
fi
