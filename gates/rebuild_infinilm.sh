#!/bin/bash
# Rebuild InfiniLM on tj-189 (x86_64 pod, hpcc 3.9.0.31, torch 2.10.0+mars3.9.0.8). No docker: runs directly on the host.
# INFINI_ROOT = the lineage's prebuilt x86_64 prefix (copied from the tj-189 transfer tree).
set -euo pipefail
export PATH=/private/shichengyu/tools/bin:$PATH
T=/root/zenghua/qwen3-transfer/worktree
XMAKE=/private/zenghua/projects/qwen3-235b-infinilm/xmake-bundle
export XMAKE_ROOT=y XMAKE_GLOBALDIR=/root/.xmake XMAKE_CONFIGDIR=/root/.xmake XMAKE_TMPDIR=/tmp/xmake
mkdir -p /root/.xmake /tmp/xmake
export LD_LIBRARY_PATH=/opt/conda/lib:/opt/hpcc-3.9.0/ompi/lib:/opt/hpcc/lib:$T/build/prefix/lib:${LD_LIBRARY_PATH:-}
export INFINI_ROOT=$T/build/prefix
export ENABLE_MARS_ATEN=1
export INFINILM_MARS_OPTIMIZE="${INFINILM_MARS_OPTIMIZE:-O0}"
export PYTHON=/opt/conda/bin/python
export PYBIND11_INCLUDE=/opt/conda/lib/python3.10/site-packages/pybind11/include
export PYTHON_INCLUDE_DIR=/opt/conda/include/python3.10
export HPCC_PATH=/opt/hpcc CUDA_PATH=/opt/hpcc CUDA_HOME=/opt/hpcc
cd $T/InfiniLM
echo "=== $(date '+%F %T') rebuild_infinilm start ==="
echo "INFINI_ROOT=$INFINI_ROOT ($(ls $INFINI_ROOT/lib/libinfini*.so | wc -l) libs)"
$XMAKE f -c -y -p release 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E 'checking|error|Error' | head -12 || true
for t in infinicore_runtime _infinicore _infinilm; do
  echo "--- $(date '+%T') xmake build $t"
  $XMAKE build -y $t 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E 'error|Error|FAILED|Linking|build ok|install ok|\[100%\]' | grep -vE 'note:|warning' | tail -30
  $XMAKE install -y $t 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | tail -2
done
echo "=== installed modules ==="
ls -la $T/InfiniLM/python/infinilm/lib/*.so $T/InfiniLM/python/infinicore/lib/*.so 2>/dev/null | awk '{print $5, $6, $7, $8, $9}'
echo "=== REBUILD-RC=0 $(date '+%F %T') ==="
