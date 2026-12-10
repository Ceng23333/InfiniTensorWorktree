#!/bin/bash
set -a; source /private/zenghua/worktrees-xstream-20261207/env_v3.sh; set +a
cd /private/zenghua/worktrees-xstream-20261207/shim-v3
for s in gm82 gm83; do
  echo "=== 06B $s (final code) ==="
  M9_IC_GEMM=1 /opt/conda/bin/python tests/m9_captured_paged.py "$s" 2>&1 | grep -v 'hc_memory\|HCR' | tail -2
done
