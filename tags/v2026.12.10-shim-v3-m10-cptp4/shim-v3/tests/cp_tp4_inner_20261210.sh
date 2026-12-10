#!/bin/bash
set -u
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export M9_IC_GEMM=1
cd /private/zenghua/worktrees-xstream-20261207/shim-v3
exec $PY tests/m9_tp4_captured.py --model /private/zenghua/Qwen3-8B

