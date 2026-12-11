#!/bin/bash
# P1 rerun with fixed v2 — clean G-M9-1 evidence
set -a; source /private/zenghua/worktrees-xstream-20261207/env_v3.sh; set +a
cd /private/zenghua/worktrees-xstream-20261207/shim-v3 || exit 1
M9_DEV=cuda:1 "$PY" tests/m9_iclinear_matrix.py --trials 100 \
  --json-out artifacts/m9/m9_iclinear_matrix_v2.json
echo "MATRIX2_EXIT=$?"
