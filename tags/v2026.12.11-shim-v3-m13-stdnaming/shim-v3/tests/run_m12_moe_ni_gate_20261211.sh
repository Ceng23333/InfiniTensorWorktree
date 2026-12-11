#!/bin/bash
set -u
# M12 GATE DRIVER — not-implemented throw enumeration for the Qwen3-MoE 30B shim
# attempt (plan/bind/key-parity/collect/closure). CPU-only by design: no cards,
# no measured phases, never co-scheduled with a measured run's accounting.
# 2026-12-11. Host: tj-112.
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
TAG=m12_moe_ni_gate_20261211
MDIR=$S/artifacts/m12/$TAG
LDIR=$S/logs/m12/$TAG
mkdir -p "$MDIR" "$LDIR"
PY=/opt/conda/bin/python
source $W/env_v3.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$W/InfiniTensorWorktree-qwen3-235b/build/prefix/lib:/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export SHIM_V3=$S
export M12_ART=$MDIR
export PYTHONPATH=$S:${PYTHONPATH:-}
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native

echo "M12 NI gate start $(date +%F' '%T)"
$PY tests/m12_moe_ni_gate.py 2>&1 | tee "$LDIR/gate.log"
RC=${PIPESTATUS[0]}
if [ "$RC" = "0" ]; then echo "M12_MOE_NI_GATE_DONE rc=0 $(date +%T)"; else echo "M12_MOE_NI_GATE_FAILED rc=$RC"; fi
exit $RC
