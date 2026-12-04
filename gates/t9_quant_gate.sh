#!/bin/bash
# Quant gate chain: wait for quant DONE -> stop standing servers -> vLLM TP8 BF16 reference (prompts + Mooncake window) ->
# vLLM TP8 int8 (prompts + window) -> verdict -> restore candidate (graph) + baseline. All 8 GPUs. Never kills during load.
cd /root/zenghua/qwen3-transfer/worktree/gates || exit 1
source ./gate_env.sh
for i in $(seq 1 720); do grep -q 'QUANT DONE' logs/quant-235b-int8.log 2>/dev/null && break; sleep 10; done
grep -q 'QUANT DONE' logs/quant-235b-int8.log || { echo "quant not done after 2 h"; exit 1; }
echo "[$(date '+%T')] quantization done -> rewrite config with broad targets, then gate chain"
$PY quantize_experts_int8.py --src /private/zenghua/Qwen_Qwen3-235B-A22B-Instruct-2507 --dst /private/zenghua/Qwen_Qwen3-235B-A22B-Instruct-2507-int8 --quant-config-only 2>&1 | grep -v Warning | tail -1
BF16=/private/zenghua/Qwen_Qwen3-235B-A22B-Instruct-2507; INT8=$BF16-int8
export MODEL_NAME=Qwen3-235B-A22B-Instruct-2507 TOKENIZER_LOCAL=/root/zenghua/tokenizer-qwen3-235b
mkdir -p $TOKENIZER_LOCAL; for f in tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json; do [ -f $BF16/$f ] && cp -n $BF16/$f $TOKENIZER_LOCAL/; done
A=$G/artifacts/quant-gate-235b-$(date +%H%M%S); mkdir -p $A; LED=$A/LEDGER.md
log() { echo "[$(date '+%T')] $*" | tee -a "$LED"; }
wait_ready() { # $1 = minutes, $2 = label
  local ok=0; for i in $(seq 1 $(( $1 * 6 ))); do
    sleep 10; curl -s -m 5 http://127.0.0.1:8400/v1/models 2>/dev/null | grep -q '"owned_by":"vllm"' && { ok=1; break; }
    kill -0 "$(cat $L/serve-vllm-tp8.pid 2>/dev/null)" 2>/dev/null || { log "$2: server process died"; grep -aiE 'error|Error|OOM|out of memory|Traceback' $L/serve-vllm-tp8.log | grep -av 'envs.py' | tail -6 | cut -c1-200 | tee -a "$LED"; return 2; }
  done
  [ $ok = 1 ] && log "$2 READY after ~$((i*10))s" || { log "$2 NOT ready after $1 min"; return 1; }
}
log "=== stop standing servers ==="; bash stop_candidate.sh | tail -1; bash stop_baseline.sh | tail -1
log "mem: $(ht-smi | grep -oE '[0-9]+/65536 MiB' | tr '\n' ' ')"
# ---- BF16 TP8 reference ----
log "--- BF16 TP8 (gmu 0.95, 16k, mnbt 4096) ---"; bash serve_vllm_tp8.sh $BF16 0.95 16384 4096 | tee -a "$LED"
wait_ready 45 "BF16 TP8"; rc=$?
if [ $rc = 2 ]; then bash stop_vllm_tp8.sh | tail -1; log "--- BF16 TP8 retry (gmu 0.93, 8k, mnbt 2048) ---"; bash serve_vllm_tp8.sh $BF16 0.93 8192 2048 | tee -a "$LED"; wait_ready 45 "BF16 TP8 retry"; rc=$?; MAXLEN_INT8=8192; else MAXLEN_INT8=16384; fi
[ $rc = 0 ] || { log "BF16 reference unavailable -> abort"; exit 1; }
log "BF16 method lines: $(grep -aE 'quantization|compressed|W8A8|Unquantized|FusedMoE' $L/serve-vllm-tp8.log | grep -av envs.py | head -3 | cut -c1-160 | tr '\n' ';')"
log "BF16 KV: $(grep -aoE 'GPU KV cache size: [0-9,]+ tokens|Maximum concurrency for 16,384 tokens per request: [0-9.]+x|Available KV cache memory: [0-9.]+ GiB' $L/serve-vllm-tp8.log | tr '\n' ';')"
$PY vllm_ref_prompts.py http://127.0.0.1:8400 $A/ref-bf16.json | tail -2 | tee -a "$LED"
log "--- BF16 Mooncake window ---"; bash mooncake_gate.sh vllm-tp8-bf16 http://127.0.0.1:8400 2>&1 | grep -aE 'aiperf rc|vllm-tp8-bf16:' | tee -a "$LED"
bash stop_vllm_tp8.sh | tail -1 | tee -a "$LED"
# ---- int8 TP8 ----
log "--- INT8 TP8 (gmu 0.90, $MAXLEN_INT8, mnbt 8192) ---"; bash serve_vllm_tp8.sh $INT8 0.90 $MAXLEN_INT8 8192 | tee -a "$LED"
wait_ready 40 "INT8 TP8"; rc=$?
if [ $rc = 2 ]; then log "INT8 load failed:"; grep -aiE 'error|Error|Traceback|No such|not supported|Unsupported|scheme' $L/serve-vllm-tp8.log | grep -av envs.py | tail -12 | cut -c1-220 | tee -a "$LED"; bash stop_vllm_tp8.sh | tail -1; exit 1; fi
[ $rc = 0 ] || { log "INT8 NOT ready"; exit 1; }
log "INT8 method lines: $(grep -aE 'quantization|compressed|W8A8|w8a8|int8|FusedMoE' $L/serve-vllm-tp8.log | grep -av envs.py | head -4 | cut -c1-160 | tr '\n' ';')"
log "INT8 KV: $(grep -aoE 'GPU KV cache size: [0-9,]+ tokens|Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+x|Available KV cache memory: [0-9.]+ GiB' $L/serve-vllm-tp8.log | tr '\n' ';')"
$PY vllm_ref_prompts.py http://127.0.0.1:8400 $A/ref-int8.json | tail -2 | tee -a "$LED"
log "--- INT8 Mooncake window ---"; bash mooncake_gate.sh vllm-tp8-int8 http://127.0.0.1:8400 2>&1 | grep -aE 'aiperf rc|vllm-tp8-int8:' | tee -a "$LED"
bash stop_vllm_tp8.sh | tail -1 | tee -a "$LED"
cp artifacts/mooncake-gate-20261203/vllm-tp8-bf16.summary.json artifacts/mooncake-gate-20261203/vllm-tp8-int8.summary.json $A/ 2>/dev/null
log "=== VERDICT ==="; $PY quant_gate_verdict.py $A/ref-bf16.json $A/ref-int8.json artifacts/mooncake-gate-20261203 vllm-tp8-bf16 vllm-tp8-int8 $A/VERDICT.json | tee -a "$LED"
# ---- restore standing state ----
log "=== restore standing state ==="
bash serve_vllm_tp4_locked.sh | tee -a "$LED"
AR=torch INFINILM_MARS_GEMM_BACKEND=torch_async CACHELEN=16384 NBLOCKS=1024 MAXNEW=2048 MAXB=32 INFINILM_EXTRA_ARGS="--enable-graph" INFINI_COMPILE_MAX_SEQ=1024 INFINI_FA_INGRAPH=decode bash serve_infinilm_tp4.sh | tee -a "$LED"
unset MODEL_NAME TOKENIZER_LOCAL
okc=0; okv=0; for i in $(seq 1 120); do sleep 10; curl -s -m 5 http://127.0.0.1:8300/v1/models 2>/dev/null | grep -q infinilm && okc=1; curl -s -m 5 http://127.0.0.1:8400/v1/models 2>/dev/null | grep -q vllm && okv=1; [ $okc = 1 ] && [ $okv = 1 ] && break; done
log "restored: candidate=$okc baseline=$okv; smoke: $(curl -s -m 60 http://127.0.0.1:8300/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Qwen3-30B-A3B-Instruct-2507","messages":[{"role":"user","content":"Briefly explain why the sky is blue during the day."}],"max_tokens":12,"temperature":0}' | python3 -c 'import sys,json; print(json.load(sys.stdin)["choices"][0]["message"]["content"][:60])' 2>/dev/null)"
log "QUANT GATE CHAIN DONE -> $A"

