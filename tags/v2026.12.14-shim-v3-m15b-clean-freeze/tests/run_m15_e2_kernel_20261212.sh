#!/bin/bash
set -u
# M15 E2 KERNEL A/B launch — the prototype's V instance with the exposed
# mha_kvcache op bound for decode steps (REQUIRE on = fail-loud if the bind
# fails). Fallback fiducial = the G-0 run. 2026-12-12.
W=/private/zenghua/worktrees-xstream-20261207
S=$W/shim-v3
TAG=m15_e2_kernel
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
export VLLM_COMPAT_IL_REQUIRE_IL_KERNEL=1
cd $S

echo "== preflight $(date +%H:%M:%S)"
if ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -Eq '^\|\s*[0-9]+\s'; then
  echo "M15_GPU_BUSY"; ht-smi | tail -14; exit 1
fi
echo "preflight clean"

nohup env $PY tests/m15_provider_proto.py --il-kernel \
  --json-out "$MDIR/proto_kernel.json" \
  > "$LDIR/kernel_ab.log" 2>&1 &
echo "launched PID $! — log: $LDIR/kernel_ab.log"
