#!/bin/bash
# P0 pre-GEMM baseline campaign — M9 plan phase P0
set -a; source /private/zenghua/worktrees-xstream-20261207/env_v3.sh; set +a
cd /private/zenghua/worktrees-xstream-20261207/shim-v3 || exit 1
mkdir -p artifacts/pregemm logs/m9
for st in gm81 gm82 gm83; do
  echo "=== pregemm 0.6B $st ==="
  "$PY" tests/m8_vllm_paged.py "$st" || echo "FAIL_${st}_06b"
  cp "artifacts/m8_vllm_paged_$st.json" "artifacts/pregemm/m8_${st}_06b.json"
done
for st in gm81 gm82 gm83; do
  echo "=== pregemm 8B $st ==="
  "$PY" tests/m8_vllm_paged.py "$st" --model /private/zenghua/Qwen3-8B || echo "FAIL_${st}_8b"
  cp "artifacts/m8_vllm_paged_$st.json" "artifacts/pregemm/m8_${st}_8b.json"
done
echo PREGEMM_DONE
