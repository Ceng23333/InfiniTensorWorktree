#!/bin/bash
set -u
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export INFINILM_MARS_GEMM_BACKEND=infiniops MODEL_DIR=/private/zenghua/Qwen3-8B
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
cd $W
mkdir -p logs/m9 artifacts/m9
pkill -9 -f eval_8b_server 2>/dev/null
sleep 3
nohup $PY tests/eval_8b_server_infinilm_paged.py 8808 $W > logs/m9/es_legBP_server.log 2>&1 &
BPID=$!
echo "BP pid=$BPID"
for i in $(seq 1 150); do
  if grep -q "ready in" logs/m9/es_legBP_server.log 2>/dev/null; then echo READY; break; fi
  kill -0 $BPID 2>/dev/null || { echo DIED; break; }
  sleep 4
done
curl -s http://127.0.0.1:8808/health; echo " <- health"
curl -s -X POST http://127.0.0.1:8808/v1/completions -d '{"prompt":"What is 2+3? Answer with the number only.","max_tokens":16}'; echo
kill $BPID; sleep 5; kill -9 $BPID 2>/dev/null
cat $W/artifacts/m9/es_infinilm_paged_latency.json 2>/dev/null | head -30
echo SMOKE_BP_DONE
