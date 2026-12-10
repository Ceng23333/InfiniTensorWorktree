#!/bin/bash
# evalscope 3-leg campaign on Qwen3-8B — GSM8K-200 via general_qa local dataset.
# Records the FULL metric set per leg (BLEU + Rouge variants from evalscope
# reports, plus post-hoc numeric accuracy from saved predictions).
set -u
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
cd $V
export INFINILM_MARS_GEMM_BACKEND=infiniops MODEL_DIR=/private/zenghua/Qwen3-8B SMOKE_LAYERS=36
PY=/opt/conda/bin/python
W=/private/zenghua/worktrees-xstream-20261207/shim-v3
DATA=/private/zenghua/evaldata/gsm8k200
DARGS='{"general_qa": {"local_path": "'$DATA'", "prompt_template": "{question}\nAnswer directly with the final numeric value only (a single number), no explanation.", "metric_list": ["BLEU", "Rouge"]}}'
GEN='{"max_tokens": 128, "temperature": 0}'
LIMIT=10

echo "=== leg A: native HF via greedy server (modelscope-free) $(date +%H:%M:%S) ==="
nohup $PY tests/eval_8b_server.py A 8806 > logs/postfix/es_legA_server.log 2>&1 &
APID=$!
for i in $(seq 1 120); do grep -q "ready in" logs/postfix/es_legA_server.log 2>/dev/null && break; sleep 5; done
$PY -m evalscope.cli.cli eval \
  --model qwen3-8b-legA-native-hf --api-url http://127.0.0.1:8806/v1 --api-key EMPTY \
  --datasets general_qa --dataset-args "$DARGS" \
  --generation-config "$GEN" --limit $LIMIT --work-dir $W/workdir/evalscope_legA \
  > logs/postfix/es_legA.log 2>&1
echo "leg A exit=$?"
kill $APID 2>/dev/null

echo "=== leg B: InfiniLM via greedy server $(date +%H:%M:%S) ==="
nohup $PY tests/eval_8b_server.py B 8804 > logs/postfix/es_legB_server.log 2>&1 &
BPID=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8804/health 2>/dev/null; grep -q "ready in" logs/postfix/es_legB_server.log 2>/dev/null && break; sleep 5; done
$PY -m evalscope.cli.cli eval \
  --model qwen3-8b-legB-infinilm --api-url http://127.0.0.1:8804/v1 --api-key EMPTY \
  --datasets general_qa --dataset-args "$DARGS" \
  --generation-config "$GEN" --limit $LIMIT --work-dir $W/workdir/evalscope_legB \
  > logs/postfix/es_legB.log 2>&1
echo "leg B exit=$?"
kill $BPID 2>/dev/null

echo "=== leg C: shim profiled captured via greedy server $(date +%H:%M:%S) ==="
nohup $PY tests/eval_8b_server.py C 8805 > logs/postfix/es_legC_server.log 2>&1 &
CPID=$!
for i in $(seq 1 120); do grep -q "ready in" logs/postfix/es_legC_server.log 2>/dev/null && break; sleep 5; done
$PY -m evalscope.cli.cli eval \
  --model qwen3-8b-legC-shim --api-url http://127.0.0.1:8805/v1 --api-key EMPTY \
  --datasets general_qa --dataset-args "$DARGS" \
  --generation-config "$GEN" --limit $LIMIT --work-dir $W/workdir/evalscope_legC \
  > logs/postfix/es_legC.log 2>&1
echo "leg C exit=$?"
kill $CPID 2>/dev/null

echo EVALSCOPE_CAMPAIGN_DONE
