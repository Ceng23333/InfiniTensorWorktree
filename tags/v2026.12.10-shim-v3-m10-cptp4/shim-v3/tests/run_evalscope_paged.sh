#!/bin/bash
# evalscope leg CP — captured PAGED decoder (M9 W3) on Qwen3-8B.
# Mirrors run_evalscope_8b.sh leg C: start CP server on port 8807, wait for
# ready, run evalscope general_qa GSM8K-200 local dataset, LIMIT=10,
# max_tokens 128, temperature 0. Dumps server latency JSON at the end.
set -u
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
export M9_IC_GEMM=1
export INFINILM_MARS_GEMM_BACKEND=infiniops MODEL_DIR=/private/zenghua/Qwen3-8B
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
DATA=/private/zenghua/evaldata/gsm8k200
DARGS='{"general_qa": {"local_path": "'$DATA'", "prompt_template": "{question}\nAnswer directly with the final numeric value only (a single number), no explanation.", "metric_list": ["BLEU", "Rouge"]}}'
GEN='{"max_tokens": 128, "temperature": 0}'
LIMIT=10
mkdir -p logs/m9 artifacts/m9

echo "=== leg CP: shim captured PAGED decoder via greedy server $(date +%H:%M:%S) ==="
EVAL_PAGED_LATENCY_OUT=$W/artifacts/m9/es_paged_latency.json \
  nohup $PY tests/eval_8b_server_paged.py 8807 $W > logs/m9/es_legCP_server.log 2>&1 &
CPID=$!
echo "server pid=$CPID"
READY=0
for i in $(seq 1 150); do   # 150 x 4s = 10 min for 8B load+capture
  if grep -q "ready in" logs/m9/es_legCP_server.log 2>/dev/null; then READY=1; break; fi
  kill -0 $CPID 2>/dev/null || break
  sleep 4
done
if [ "$READY" != "1" ]; then
  echo "LEG_CP_SERVER_NOT_READY"; tail -30 logs/m9/es_legCP_server.log; exit 1
fi
curl -s http://127.0.0.1:8807/health; echo " <- health"

$PY -m evalscope.cli.cli eval \
  --model qwen3-8b-legCP-paged --api-url http://127.0.0.1:8807/v1 --api-key EMPTY \
  --datasets general_qa --dataset-args "$DARGS" \
  --generation-config "$GEN" --limit $LIMIT --work-dir $W/workdir/evalscope_legCP \
  > logs/m9/es_legCP.log 2>&1
echo "leg CP exit=$?"

kill $CPID 2>/dev/null
sleep 5
kill -9 $CPID 2>/dev/null
# server dumps its latency JSON on SIGTERM; if the dump is missing (kill raced
# exit), copy whatever exists — the file path is set via env at launch.
ls -la $W/artifacts/m9/es_paged_latency.json
tail -5 logs/m9/es_legCP_server.log
echo EVALSCOPE_LEG_CP_DONE
