#!/bin/bash
# t10 Day-2 chain (all 8 GPUs; standing state stopped):
#   30B-int8 graph real-weights check (exclusive GPUs) -> IG0 235B TP8 paged skip-load (eager, graph) -> mode decision
#   -> TP8 server (real weights) -> IG1 probes vs vLLM int8 reference -> IG2 determinism -> IG3 Mooncake gate
#   -> IG4 campaign cells (InfiniLM; then vLLM int8 TP8 reference cells if RUN_VLLM_CELLS=1) -> restore standing state.
# Never kills during load / ctx creation; drain-checks before every relaunch.
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
cd $G
Q=/private/zenghua/Qwen_Qwen3-235B-A22B-Instruct-2507-int8
Q30=${Q30:-/private/zenghua/Qwen3-30B-A3B-Instruct-2507-int8}
# Paged KV is allocated per layer: 94 layers x (256 tokens x 1 KV head x 128 x 2B = 64 KiB, K and V) = 11.75 MiB per block
# per rank (48 KiB/token). 2048 blocks = 24 GB/rank -> OOM at the first GEMM beside ~30 GB of int8 weights (IG0 16:19).
# 1024 blocks = 12 GB = 262k tokens (~32 x 8k; the gate window peaks near 12 x 9k).
NB=${NBLOCKS:-1024}
A=$G/artifacts/int8-235b-$(date +%Y%m%d-%H%M%S); mkdir -p "$A"; LED=$A/LEDGER.md
log() { echo "[$(date '+%T')] $*" | tee -a "$LED"; }
TRAPS='Aborted|core dumped|IllegalAddress|AcceleratorError|memory violation|Memory violation|terminate called'
ALL8="0,1,2,3,4,5,6,7"
drain() { local busy=9; for i in $(seq 1 60); do busy=$(ht-smi 2>/dev/null | grep -oE '[0-9]+/65536 MiB' | awk -F/ '$1>3000{c++} END{print c+0}'); [ "$busy" = 0 ] && break; sleep 5; done
  log "GPUs busy(>3GB)=$busy after ~$((i*5))s: $(ht-smi | grep -oE '[0-9]+/65536 MiB' | tr '\n' ' ')"; [ "$busy" = 0 ]; }

log "=== DAY2 START (vllm cells: ${RUN_VLLM_CELLS:-1}) ==="
log "--- stop standing state ---"
bash stop_candidate.sh | tail -1 | tee -a "$LED"; bash stop_baseline.sh | tail -1 | tee -a "$LED"
drain || { log "ABORT: GPUs did not drain"; log "DAY2-DONE (aborted)"; exit 1; }

if [ "${SKIP_30B_CHECK:-0}" = 1 ]; then log "--- W2 check skipped (already passed today: w8a8-real-graph golden, 610 ms) ---"
else
log "--- W2 check: 30B int8 REAL weights, graph mode, exclusive GPUs 4-7 (co-resident capture hangs) ---"
unset HPCC_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES   # the TP4 helpers default to GPUs 4-7
MODEL=$Q30 EXTRA="" GATE_TIMEOUT=1500 TAG=w8a8-real-graph bash tp4_graph_one.sh 1 2>&1 | tail -1 | tee -a "$LED"
F=$(ls -t $L/w8a8-real-graph-*.log | head -1); log "30B int8 graph response: $(grep -a -A1 '===Response===' "$F" | tail -1 | cut -c1-120)"
log "30B int8 graph golden-identical: $(grep -ac 'The sky appears blue during the day because molecules in the Earth' "$F")"
unset MODEL
drain || { log "ABORT after 30B checks"; log "DAY2-DONE (aborted)"; exit 1; }
fi

log "--- W5 IG0: 235B int8 TP8 paged skip-load (all 8 GPUs, num-blocks $NB) ---"
export HPCC_VISIBLE_DEVICES=$ALL8 CUDA_VISIBLE_DEVICES=$ALL8
SHORT="Briefly explain why the sky is blue during the day."
cd "$T/InfiniLM"
hrun() { local name=$1; local F=$A/$name.log; shift
  local t0=$(date +%s); timeout "${IG0_TMO:-1200}" "$PY" examples/test_infer.py --model "$Q" --device mars --tp 8 --ep 1 --moe-ep-backend disabled \
    --enable-paged-attn --disable-prefix-caching --batch-size 1 --max-batch-size 1 --max-cache-len 16384 --num-blocks "$NB" \
    --max-new-tokens 32 --temperature 0 --dtype bfloat16 --prompt "$SHORT" --skip-load "$@" > "$F" 2>&1; local rc=$?
  log "$name: rc=$rc wall=$(( $(date +%s)-t0 ))s responses=$(grep -ac '===Response===' "$F") traps=$(grep -acE "$TRAPS" "$F") $(grep -aoE 'device_segments=[0-9]+' "$F" | head -1) sel=$(grep -ac 'selected=true' "$F") ib=$(grep -ac 'Packet type error' "$F") kv=$(grep -aoE 'Using Paged KV Cache with num_blocks=[0-9]+' "$F" | head -1)"
  [ "$(grep -acE "$TRAPS" "$F")" = 0 ] && [ $rc = 0 ]; }
IG0E=0; IG0G=0
hrun ig0-skipload-eager && IG0E=1
INFINILM_MARS_GEMM_BACKEND=torch_async INFINI_COMPILE_MAX_SEQ=1024 INFINI_FA_INGRAPH=decode INFINI_DECODE_GRAPH_DIAGNOSTICS=1 INFINILM_TP_AR_BACKEND=torch \
  hrun ig0-skipload-graph --enable-graph && IG0G=1
cd "$G"
log "IG0: eager=$IG0E graph=$IG0G"
if [ "$IG0G" = 1 ]; then MODE=graph; else MODE=eager; fi
if [ "$IG0E" != 1 ]; then MODE=none; fi   # the eager skip-load is the baseline bring-up; do not spend a 60-min load on a broken one
log "--- mode decision: $MODE ---"

log "--- TP8 server (real weights, $MODE) ---"
if [ "$MODE" = none ]; then log "IG0 eager failed -> server launch skipped";
elif [ "$MODE" = graph ]; then
  INFINILM_MARS_GEMM_BACKEND=torch_async INFINILM_TP_AR_BACKEND=torch CACHELEN=16384 NBLOCKS=$NB MAXNEW=2048 MAXB=32 \
    INFINILM_EXTRA_ARGS="--enable-graph" INFINI_COMPILE_MAX_SEQ=1024 INFINI_FA_INGRAPH=decode MODEL=$Q bash serve_infinilm_tp8.sh | tee -a "$LED"
else
  INFINILM_MARS_GEMM_BACKEND=torch_async CACHELEN=16384 NBLOCKS=$NB MAXNEW=2048 MAXB=32 MODEL=$Q bash serve_infinilm_tp8.sh | tee -a "$LED"
fi
ok=0
if [ "$MODE" != none ]; then SPID=$(cat $L/serve-infinilm-tp8.pid)
for i in $(seq 1 900); do sleep 10; curl -s -m 5 http://127.0.0.1:8300/v1/models 2>/dev/null | grep -q infinilm && { ok=1; break; }
  kill -0 "$SPID" 2>/dev/null || { log "TP8 server DIED during load:"; grep -aiE 'error|Error|Traceback|out of memory|Dtype|mismatch' $L/serve-infinilm-tp8.log | tail -8 | cut -c1-220 | tee -a "$LED"; break; }; done
fi
if [ "$ok" != 1 ]; then log "server not ready (mode=$MODE) -> skip measurements"; [ "$MODE" != none ] && bash stop_infinilm_tp8.sh | tail -1; else
  log "TP8 server READY after ~$((i*10))s; $(tr '\0' ' ' < /proc/$SPID/cmdline | grep -oE -- '--enable-graph|--tp 8' | tr '\n' ' ')"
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
  MODEL_NAME=Qwen3-235B-A22B-Instruct-2507 TOKENIZER_LOCAL=/root/zenghua/tokenizer-qwen3-235b bash mooncake_gate.sh infinilm-235b-int8-$MODE http://127.0.0.1:8300 2>&1 | tee -a "$LED" | tail -8 | cut -c1-400
  log "IG3 traps after gate: $(grep -acE "$TRAPS" $L/serve-infinilm-tp8.log)"
  log "--- IG4: campaign cells ---"
  SERVE_TAG=tp8 CAMPAIGN_DIR=$A/campaign bash campaign.sh infinilm 2>&1 | grep -avE '^\s*$' | tail -14 | tee -a "$LED"
  log "traps in server log: $(grep -acE "$TRAPS" $L/serve-infinilm-tp8.log)"
  bash stop_infinilm_tp8.sh | tail -1 | tee -a "$LED"
fi
drain | tee -a "$LED"
if [ "${RUN_VLLM_CELLS:-1}" = 1 ]; then
  log "--- vLLM int8 TP8 reference cells (campaign) ---"
  export MODEL_NAME=Qwen3-235B-A22B-Instruct-2507   # vLLM validates the model name; the campaign clients pass it
  bash serve_vllm_tp8.sh $Q 0.90 16384 8192 Qwen3-235B-A22B-Instruct-2507 | tee -a "$LED"
  ok=0; for i in $(seq 1 240); do sleep 10; curl -s -m 5 http://127.0.0.1:8400/v1/models 2>/dev/null | grep -q '"owned_by":"vllm"' && { ok=1; break; }; done
  if [ $ok = 1 ]; then CAMPAIGN_DIR=$A/campaign bash campaign.sh vllm 2>&1 | grep -avE '^\s*$' | tail -8 | tee -a "$LED"
    $PY campaign_report.py $A/campaign 2>&1 | tee $A/campaign_matrix.md | tee -a "$LED" || true; else log "vLLM int8 TP8 not ready -> cells skipped"; fi
  bash stop_vllm_tp8.sh | tail -1 | tee -a "$LED"
  drain | tee -a "$LED"
fi
log "--- restore standing state ---"
unset MODEL MODEL_NAME TOKENIZER_LOCAL INFINILM_EXTRA_ARGS INFINI_COMPILE_MAX_SEQ INFINI_FA_INGRAPH INFINILM_TP_AR_BACKEND
bash serve_vllm_tp4_locked.sh | tee -a "$LED" | tail -1
INFINILM_MARS_GEMM_BACKEND=torch_async INFINILM_TP_AR_BACKEND=torch CACHELEN=16384 NBLOCKS=1024 MAXNEW=2048 MAXB=32 INFINILM_EXTRA_ARGS="--enable-graph" INFINI_COMPILE_MAX_SEQ=1024 INFINI_FA_INGRAPH=decode bash serve_infinilm_tp4.sh | tee -a "$LED" | tail -1
okc=0; okv=0; for i in $(seq 1 150); do sleep 10; curl -s -m 5 http://127.0.0.1:8300/v1/models 2>/dev/null | grep -q infinilm && okc=1; curl -s -m 5 http://127.0.0.1:8400/v1/models 2>/dev/null | grep -q vllm && okv=1; [ $okc = 1 ] && [ $okv = 1 ] && break; done
log "restored: candidate=$okc baseline=$okv; smoke: $(curl -s -m 120 http://127.0.0.1:8300/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Qwen3-30B-A3B-Instruct-2507","messages":[{"role":"user","content":"Briefly explain why the sky is blue during the day."}],"max_tokens":12,"temperature":0}' | $PY -c 'import sys,json; print(json.load(sys.stdin)["choices"][0]["message"]["content"][:70])' 2>/dev/null)"
log "DAY2-DONE -> $A"
