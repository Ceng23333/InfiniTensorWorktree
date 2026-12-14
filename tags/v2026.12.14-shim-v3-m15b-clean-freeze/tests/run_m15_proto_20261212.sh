#!/bin/bash
set -u
# M15 S2 PROTOTYPE launch — provider steps outside the engine, 8B TP1,
# both instances (V ruleset / H HF-bound). Dev-grade preflight (fail-closed),
# nohup-protected. 2026-12-12.
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
TAG=m15_proto_20261212
MDIR=$S/artifacts/m15/$TAG
LDIR=$S/logs/m15/$TAG
mkdir -p "$MDIR" "$LDIR"
PY=/opt/conda/bin/python
QREPO=$W/InfiniTensorWorktree-qwen3-235b
source $W/env_v3.sh >/dev/null 2>&1 || true
export PYTHONPATH=$S:$S/tests:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$QREPO/InfiniLM/python/infinicore/lib:$QREPO/InfiniLM/python/infinilm/lib:$QREPO/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native   # F-M9-8a: REQUIRED for paged
export HCCL_SOCKET_IFNAME=eth0
export INFINITORCH_NI_LEDGER=$MDIR/m15_ni_ledger.jsonl
: > "$INFINITORCH_NI_LEDGER"
cd $S

echo "== preflight $(date +%H:%M:%S)"
if ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then
  echo "M15_GPU_BUSY"; ht-smi | tail -14; exit 1
fi
echo "preflight clean"

nohup env $PY tests/m15_provider_proto.py \
  --json-out "$MDIR/proto_fiducial.json" \
  > "$LDIR/proto.log" 2>&1 &
echo "launched PID $! — log: $LDIR/proto.log"
