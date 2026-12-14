#!/bin/bash
# G-M9-2: full bitwise gate re-run + perf checkpoint on the ic GEMM path
set -a; source /private/zenghua/worktrees-xstream-20261207/env_v3.sh; set +a
cd /private/zenghua/worktrees-xstream-20261207/shim-v3 || exit 1
mkdir -p artifacts/m9 logs/m9
export M9_IC_GEMM=1
for st in gm82 gm83 gm84; do
  echo "=== ic 0.6B $st ==="
  "$PY" tests/m8_vllm_paged.py "$st" || echo "FAIL_${st}_06b"
  cp "artifacts/m8_vllm_paged_$st.json" "artifacts/m9/m9_ic_${st}_06b.json"
done
for st in gm81 gm82 gm83 gm84; do
  echo "=== ic 8B $st ==="
  "$PY" tests/m8_vllm_paged.py "$st" --model /private/zenghua/Qwen3-8B || echo "FAIL_${st}_8b"
  cp "artifacts/m8_vllm_paged_$st.json" "artifacts/m9/m9_ic_${st}_8b.json"
done
echo IC_GATES_DONE
