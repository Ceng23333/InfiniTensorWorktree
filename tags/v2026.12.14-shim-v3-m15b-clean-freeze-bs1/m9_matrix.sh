#!/bin/bash
# P1 full ic-linear differential matrix — M9 plan phase P1 (cuda:1, away from the campaign)
set -a; source /private/zenghua/worktrees-xstream-20261207/env_v3.sh; set +a
cd /private/zenghua/worktrees-xstream-20261207/shim-v3 || exit 1
mkdir -p artifacts/m9 logs/m9
M9_DEV=cuda:1 "$PY" tests/m9_iclinear_matrix.py --trials 100 \
  --json-out artifacts/m9/m9_iclinear_matrix.json
echo "MATRIX_EXIT=$?"
