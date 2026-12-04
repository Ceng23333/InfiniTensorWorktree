#!/bin/bash
# t10: measurement chain for the 235B int8 TP8 server with an EXPLICIT config, then IG1/IG2/IG3/IG4, then restore.
# Env (all optional): MODE=eager|graph (default eager)  AR=torch|libinfiniccl (graph: torch)  NB=1024 (paged blocks)
#   MNBT=4096 (max num batched tokens)  MAXSEQ=1024 (INFINI_COMPILE_MAX_SEQ, graph only)  LABEL (ledger tag, default $MODE)
#   STOP_STANDING=1 (stop candidate+baseline first)  NO_RESTORE=1  IG0_CHECK=1 (skip-load capture check with this config first)
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
cd $G
MODE=${MODE:-eager}
if [ -z "$AR" ]; then if [ "$MODE" = graph ]; then AR=torch; else AR=libinfiniccl; fi; fi
NB=${NB:-1024}; MNBT=${MNBT:-4096}; MAXSEQ=${MAXSEQ:-1024}; LABEL=${LABEL:-$MODE}
Q=/private/zenghua/Qwen_Qwen3-235B-A22B-Instruct-2507-int8
A=$G/artifacts/int8-235b-$LABEL-$(date +%Y%m%d-%H%M%S); mkdir -p "$A"; LED=$A/LEDGER.md
log() { echo "[$(date '+%T')] $*" | tee -a "$LED"; }
TRAPS='Aborted|core dumped|IllegalAddress|AcceleratorError|memory violation|Memory violation|terminate called'
drain() { local busy=9; for i in $(seq 1 60); do busy=$(ht-smi 2>/dev/null | grep -oE '[0-9]+/65536 MiB' | awk -F/ '$1>3000{c++} END{print c+0}'); [ "$busy" = 0 ] && break; sleep 5; done
  log "GPUs busy(>3GB)=$busy after ~$((i*5))s: $(ht-smi | grep -oE '[0-9]+/65536 MiB' | tr '\n' ' ')"; [ "$busy" = 0 ]; }
log "=== MEASURE START: MODE=$MODE AR=$AR NB=$NB MNBT=$MNBT MAXSEQ=$MAXSEQ label=$LABEL ==="
if [ "${STOP_STANDING:-0}" = 1 ]; then bash stop_candidate.sh | tail -1 | tee -a "$LED"; bash stop_baseline.sh | tail -1 | tee -a "$LED"; fi
drain || { log "ABORT: GPUs busy"; log "MEASURE-DONE (aborted)"; exit 1; }

GARGS=""; GENV=()
if [ "$MODE" = graph ]; then GARGS="--enable-graph"; fi

if [ "${IG0_CHECK:-0}" = 1 ]; then
  log "--- IG0 check with this config (skip-load, 8 GPUs) ---"
  export HPCC_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  SHORT="Briefly explain why the sky is blue during the day."; F=$A/ig0-check.log; t0=$(date +%s)
  (cd "$T/InfiniLM" && PYTHONFAULTHANDLER=1 INFINILM_MARS_GEMM_BACKEND=torch_async INFINI_COMPILE_MAX_SEQ=$MAXSEQ INFINI_MAX_NUM_BATCHED_TOKENS=$MNBT \
    INFINI_FA_INGRAPH=decode INFINI_DECODE_GRAPH_DIAGNOSTICS=1 INFINILM_TP_AR_BACKEND=$AR timeout 900 "$PY" examples/test_infer.py --model "$Q" --device mars --tp 8 --ep 1 \
    --moe-ep-backend disabled --enable-paged-attn --disable-prefix-caching --batch-size 1 --max-batch-size 1 --max-cache-len 16384 --num-blocks "$NB" \
    --max-new-tokens 32 --temperature 0 --dtype bfloat16 --prompt "$SHORT" --skip-load $GARGS > "$F" 2>&1)
  rc=$?; log "ig0-check: rc=$rc wall=$(( $(date +%s)-t0 ))s resp=$(grep -ac '===Response===' "$F") traps=$(grep -acE "$TRAPS" "$F") $(grep -aoE 'device_segments=[0-9]+' "$F" | head -1) $(grep -aoE 'total_time: [0-9.]+ ms' "$F" | tail -1)"
  drain | tee -a "$LED"; [ $rc = 0 ] || { log "IG0 check failed -> no server launch"; log "MEASURE-DONE (ig0 failed)"; exit 1; }
fi

log "--- TP8 server (real weights) ---"
export INFINILM_MARS_GEMM_BACKEND=torch_async INFINILM_TP_AR_BACKEND=$AR CACHELEN=16384 NBLOCKS=$NB MAXNEW=2048 MAXB=32
export INFINI_MAX_NUM_BATCHED_TOKENS=$MNBT MODEL=$Q INFINILM_LOAD_TIMING=${INFINILM_LOAD_TIMING:-1}
if [ "$MODE" = graph ]; then
  export INFINILM_EXTRA_ARGS="--enable-graph" INFINI_COMPILE_MAX_SEQ=$MAXSEQ INFINI_FA_INGRAPH=decode
else
  unset INFINILM_EXTRA_ARGS INFINI_COMPILE_MAX_SEQ INFINI_FA_INGRAPH
fi
bash serve_infinilm_tp8.sh | tee -a "$LED"
SPID=$(cat $L/serve-infinilm-tp8.pid); ok=0
for i in $(seq 1 900); do sleep 10; curl -s -m 5 http://127.0.0.1:8300/v1/models 2>/dev/null | grep -q infinilm && { ok=1; break; }
  kill -0 "$SPID" 2>/dev/null || { log "TP8 server DIED during load:"; grep -aiE 'error|Error|Traceback|out of memory|Dtype|mismatch' $L/serve-infinilm-tp8.log | tail -8 | cut -c1-220 | tee -a "$LED"; break; }; done
if [ "$ok" != 1 ]; then log "server not ready -> skip measurements"; bash stop_infinilm_tp8.sh | tail -1; else
  log "TP8 server READY after ~$((i*10))s; $(tr '\0' ' ' < /proc/$SPID/cmdline | grep -oE -- '--enable-graph|--tp 8|--num-blocks [0-9]+' | tr '\n' ' '); mem: $(ht-smi | grep -oE '[0-9]+/65536 MiB' | head -1)"
  cp $L/serve-infinilm-tp8.log $A/serve-infinilm-tp8.log
  log "--- IG1: 10-prompt greedy vs vLLM int8 reference ---"
  $PY vllm_ref_prompts.py http://127.0.0.1:8300 $A/ref-infinilm-int8.json 48 | tail -11 | tee -a "$LED"
  $PY ref_compare.py $A/ref-infinilm-int8.json $G/artifacts/quant-gate-235b-v2-112250/ref-int8.json > $A/ig1-vs-vllm-int8.txt; rc1=$?
  tee -a "$LED" < $A/ig1-vs-vllm-int8.txt; log "IG1 vs vLLM-int8 rc=$rc1 (0 = PASS: >=8/10 exact, or sim>=0.85 with 0 garbage)"
  $PY ref_compare.py $A/ref-infinilm-int8.json $G/artifacts/quant-gate-235b-102727/ref-bf16.json > $A/ig1-vs-vllm-bf16.txt; rc2=$?
  tee -a "$LED" < $A/ig1-vs-vllm-bf16.txt; log "IG1 vs vLLM-bf16 rc=$rc2"
  log "--- IG2: determinism (3x ident8 short, 1x amplified) ---"
  IG2=0; for r in 1 2 3; do $PY ident8.py http://127.0.0.1:8300 - 32 | tee -a "$LED" && IG2=$((IG2+1)); done
  $PY ident8.py http://127.0.0.1:8300 $G/amplified_prompt.txt 32 | tee -a "$LED"; log "IG2 ident8 short identical runs: $IG2/3"
  log "--- IG2b: single-position glitch repro (Day-2 eager echoed '3x + 7 = combustible' for prompt 4): 3x sequential greedy ---"
  for r in 1 2 3; do
    curl -s -m 300 http://127.0.0.1:8300/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"x","messages":[{"role":"user","content":"Solve: if 3x + 7 = 22, what is x?"}],"max_tokens":24,"temperature":0}' | $PY -c 'import sys,json; print("  p4:", repr((json.load(sys.stdin)["choices"][0]["message"]["content"] or "")[:110]))' 2>&1 | tee -a "$LED"
  done
  log "--- IG3: Mooncake gate (148 reqs @16k) ---"
  MODEL_NAME=Qwen3-235B-A22B-Instruct-2507 TOKENIZER_LOCAL=/root/zenghua/tokenizer-qwen3-235b bash mooncake_gate.sh infinilm-235b-int8-$LABEL http://127.0.0.1:8300 2>&1 | tee -a "$LED" | tail -8 | cut -c1-400
  log "IG3 traps after gate: $(grep -acE "$TRAPS" $L/serve-infinilm-tp8.log)"
  log "--- IG4: campaign cells ---"
  SERVE_TAG=tp8 CAMPAIGN_DIR=$A/campaign bash campaign.sh infinilm 2>&1 | grep -avE '^\s*$' | tail -14 | tee -a "$LED"
  log "traps in server log: $(grep -acE "$TRAPS" $L/serve-infinilm-tp8.log)"
  cp $L/serve-infinilm-tp8.log $A/serve-infinilm-tp8-after.log
  bash stop_infinilm_tp8.sh | tail -1 | tee -a "$LED"
fi
drain | tee -a "$LED"
if [ "${NO_RESTORE:-0}" != 1 ]; then
  log "--- restore standing state ---"
  unset MODEL MODEL_NAME TOKENIZER_LOCAL INFINILM_EXTRA_ARGS INFINI_COMPILE_MAX_SEQ INFINI_FA_INGRAPH INFINILM_TP_AR_BACKEND INFINI_MAX_NUM_BATCHED_TOKENS
  bash serve_vllm_tp4_locked.sh | tee -a "$LED" | tail -1
  INFINILM_MARS_GEMM_BACKEND=torch_async INFINILM_TP_AR_BACKEND=torch CACHELEN=16384 NBLOCKS=1024 MAXNEW=2048 MAXB=32 INFINILM_EXTRA_ARGS="--enable-graph" INFINI_COMPILE_MAX_SEQ=1024 INFINI_FA_INGRAPH=decode bash serve_infinilm_tp4.sh | tee -a "$LED" | tail -1
  okc=0; okv=0; for i in $(seq 1 150); do sleep 10; curl -s -m 5 http://127.0.0.1:8300/v1/models 2>/dev/null | grep -q infinilm && okc=1; curl -s -m 5 http://127.0.0.1:8400/v1/models 2>/dev/null | grep -q vllm && okv=1; [ $okc = 1 ] && [ $okv = 1 ] && break; done
  log "restored: candidate=$okc baseline=$okv; smoke: $(curl -s -m 120 http://127.0.0.1:8300/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Qwen3-30B-A3B-Instruct-2507","messages":[{"role":"user","content":"Briefly explain why the sky is blue during the day."}],"max_tokens":12,"temperature":0}' | $PY -c 'import sys,json; print(json.load(sys.stdin)["choices"][0]["message"]["content"][:70])' 2>/dev/null)"
fi
log "MEASURE-DONE -> $A"
