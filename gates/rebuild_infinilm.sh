#!/bin/bash
# Rebuild InfiniLM on metax-8 (recreation of the lost gates/rebuild_infinilm.sh; same env as the metax-9 one).
set -euo pipefail
export XMAKE_ROOT=y
# xmake in qwen3-gates is a host-copied install: it needs its program dir pointed out explicitly
export XMAKE_PROGRAM_DIR=/root/.local/share/xmake XMAKE_GLOBALDIR=/root/.xmake XMAKE_CONFIGDIR=/root/.xmake XMAKE_TMPDIR=/tmp/xmake
mkdir -p /root/.xmake /tmp/xmake
export INFINI_ROOT=/workspace/worktree/build/prefix-arm64
export ENABLE_MARS_ATEN=1
export INFINILM_MARS_OPTIMIZE="${INFINILM_MARS_OPTIMIZE:-O0}"
export PYTHON=/opt/conda/bin/python
export PYBIND11_INCLUDE=/opt/conda/lib/python3.10/site-packages/pybind11/include
export PYTHON_INCLUDE_DIR=/opt/conda/include/python3.10
export HPCC_PATH=/opt/hpcc-3.7.0 CUDA_PATH=/opt/hpcc-3.7.0 CUDA_HOME=/opt/hpcc-3.7.0
export LD_LIBRARY_PATH=$INFINI_ROOT/lib64:$INFINI_ROOT/lib:/opt/hpcc-3.7.0/lib:/opt/conda/lib
cd /workspace/worktree/InfiniLM
echo "=== $(date '+%F %T') rebuild_infinilm start (xmake $(xmake --version 2>&1 | head -1 | cut -c1-40)) ==="
xmake f -c -y -p release 2>&1 | tail -5 || true
for t in infinicore_runtime _infinicore _infinilm; do
  echo "--- $(date '+%T') xmake build $t"
  xmake build -y $t 2>&1 | grep -E 'error|Error|FAILED|warning: |Linking|\.so|succeeded|build ok' | grep -vE 'note:' | tail -30
  xmake install -y $t 2>&1 | tail -2
done
echo "=== installed ==="; ls -la $INFINI_ROOT/lib64/ | grep -E 'infini' | awk '{print $5, $9}'
ls -la $INFINI_ROOT/lib/python*/site-packages/ 2>/dev/null | head; find $INFINI_ROOT -name "_infinilm*.so" -o -name "_infinicore*.so" | head
echo "=== $(date '+%F %T') rebuild_infinilm done ==="
