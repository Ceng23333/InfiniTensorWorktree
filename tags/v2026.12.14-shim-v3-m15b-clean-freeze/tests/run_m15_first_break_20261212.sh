#!/bin/bash
set -u
# M15 S1 FIRST-BREAK launch — vllm_compat_il ruleset on the gm84 instrument
# (0.6B, shim-side IL paged pool). Dev-grade preflight (fail-closed), run
# nohup-protected (ssh resets on this jump host). 2026-12-12.
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
TAG=m15_first_break_20261212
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

nohup env $PY tests/m15_ruleset_first_break.py \
  --json-out "$MDIR/ruleset_first_break_0p6b.json" \
  > "$LDIR/first_break.log" 2>&1 &
echo "launched PID $! — log: $LDIR/first_break.log"
