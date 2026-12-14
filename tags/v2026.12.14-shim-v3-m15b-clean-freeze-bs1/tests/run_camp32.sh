#!/bin/bash
# CAMPAIGN 32B — three arms, serialized (62 GiB each on a 63.59 GiB card)
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
cd "$V"
export INFINILM_MARS_GEMM_BACKEND=infiniops
export MODEL_DIR=/private/zenghua/Qwen3-32B
run() {
  local n="$1"; shift
  echo "=== $n ==="
  timeout -k 30 1800 "$PY" "$@" > "logs/postfix/$n.log" 2>&1
  echo "$n EXIT=$?"
  grep -e "camp32" "logs/postfix/$n.log" | tail -1
}
run camp32_A tests/camp32_a.py artifacts/camp32_a.json
run camp32_B tests/camp32_b.py artifacts/camp32_b.json
run camp32_C tests/camp32_c.py artifacts/camp32_c.json
echo "=== 32B CAMPAIGN DONE ==="
