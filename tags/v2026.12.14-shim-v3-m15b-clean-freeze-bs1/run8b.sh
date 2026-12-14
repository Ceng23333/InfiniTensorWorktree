#!/bin/bash
set -a; source /private/zenghua/worktrees-xstream-20261207/env_v3.sh; set +a
cd /private/zenghua/worktrees-xstream-20261207/shim-v3
M=/private/zenghua/Qwen3-8B
for s in gm81 gm82 gm83 perf; do
  echo "=== 8B $s ==="
  M8_MODEL=$M M9_IC_GEMM=1 /opt/conda/bin/python tests/m9_captured_paged.py "$s" --model "$M" 2>&1 | grep -v 'hc_memory\|HCR' | tail -3
done
