#!/bin/bash
# G-M9-2 catch-up: post-fix re-runs (0.6B gm83/gm84, 8B gm82)
set -a; source /private/zenghua/worktrees-xstream-20261207/env_v3.sh; set +a
cd /private/zenghua/worktrees-xstream-20261207/shim-v3 || exit 1
export M9_IC_GEMM=1
echo "=== catchup 0.6B gm83 ==="
"$PY" tests/m8_vllm_paged.py gm83 && cp artifacts/m8_vllm_paged_gm83.json artifacts/m9/m9_ic_gm83_06b.json
echo "=== catchup 0.6B gm84 ==="
"$PY" tests/m8_vllm_paged.py gm84 && cp artifacts/m8_vllm_paged_gm84.json artifacts/m9/m9_ic_gm84_06b.json
echo "=== catchup 8B gm82 ==="
"$PY" tests/m8_vllm_paged.py gm82 --model /private/zenghua/Qwen3-8B && cp artifacts/m8_vllm_paged_gm82.json artifacts/m9/m9_ic_gm82_8b.json
cp artifacts/m8_vllm_paged_gm81.json artifacts/m9/m9_ic_gm81_06b.json
echo CATCHUP_DONE
