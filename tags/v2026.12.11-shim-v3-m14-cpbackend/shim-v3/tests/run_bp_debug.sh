#!/bin/bash
set -u
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export INFINILM_MARS_GEMM_BACKEND=infiniops
cd /private/zenghua/worktrees-xstream-20261207/shim-v3
/opt/conda/bin/python tests/bp_debug3.py
echo BP_DEBUG_EXIT=$?
