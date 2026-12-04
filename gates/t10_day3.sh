#!/bin/bash
# t10: Day-3 driver v2. Waits for the Day-2 chain (which restores the standing state), stops it, then:
#   1) fast-load validation on the 30B int8 (eager, real weights, INFINILM_FAST_LOAD=1): must be golden; logs pinned + wall
#   2) TP8 capture matrix (AR backend x KV x chunk x INFINI_COMPILE_MAX_SEQ)
#   3) first PASSING config by priority (m7 m5 m4 m3 m1 m6 m2) -> graph-mode measurement chain (fast loader if validated)
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
cd $G
for i in $(seq 1 1440); do pgrep -f t10_day2_chain.sh >/dev/null || break; sleep 10; done
pgrep -f t10_day2_chain.sh >/dev/null && { echo "day2 chain still running after 240 min"; exit 1; }
D2=$(ls -td $G/artifacts/int8-235b-2* | head -1); echo "day2 ledger tail:"; tail -3 $D2/LEDGER.md | cut -c1-200
L3=$L/t10_day3_driver.log; exec >> $L3 2>&1
log() { echo "[$(date '+%T')] $*"; }
log "DAY3 START"
bash stop_candidate.sh | tail -1; bash stop_baseline.sh | tail -1
busy=9; for i in $(seq 1 60); do busy=$(ht-smi | grep -oE '[0-9]+/65536 MiB' | awk -F/ '$1>3000{c++} END{print c+0}'); [ "$busy" = 0 ] && break; sleep 5; done
log "GPUs busy=$busy"
Q30=/private/zenghua/Qwen3-30B-A3B-Instruct-2507-int8
FAST=0
log "--- fast-load validation: 30B int8 real weights, eager, INFINILM_FAST_LOAD=1 ---"
OUT=$(INFINILM_FAST_LOAD=1 MODEL=$Q30 TAG=w8a8-real-eager-fast GATE_TIMEOUT=1500 bash run_gate.sh tp4-paged-b1 2>&1 | tail -1); log "$OUT"; unset MODEL
F=$(ls -t $L/w8a8-real-eager-fast-*.log | head -1)
PIN=$(grep -aoE 'pinned=(True|False) current_device=[^ ]+' "$F" | head -1); ANCH=$(grep -ac 'sky appears blue' "$F")
if [ "$ANCH" = 1 ]; then FAST=1; fi
log "fast-load validation: anchors=$ANCH $PIN -> FAST=$FAST"
if [ "$FAST" = 1 ]; then export INFINILM_FAST_LOAD=1; else unset INFINILM_FAST_LOAD; fi
bash $G/t10_capture_matrix.sh
M=$(ls -td $G/artifacts/int8-235b-capture-* | head -1); log "matrix ledger: $M/LEDGER.md"; cat $M/LEDGER.md | cut -c1-330
PICK=""
for k in m7 m5 m4 m3 m1 m6 m2; do
  line=$(grep -a "^\[.*\] $k-" $M/LEDGER.md | tail -1)
  if echo "$line" | grep -q 'rc=0 ' && echo "$line" | grep -q 'resp=1 ' && echo "$line" | grep -q 'traps=0 ' && echo "$line" | grep -q 'device_segments='; then
    PICK=$(echo "$line" | sed -E 's/.*\] (m[0-9]-[a-z0-9-]+):.*/\1/'); break; fi
done
log "PICK=$PICK (m0 eager+torch AR: $(grep -a '^\[.*\] m0-' $M/LEDGER.md | grep -oE 'rc=[0-9]+|resp=[0-9]+|traps=[0-9]+' | tr '\n' ' '))"
if [ -z "$PICK" ]; then
  log "no graph config passed -> restore standing state and stop"
  bash serve_vllm_tp4_locked.sh | tail -1
  INFINILM_MARS_GEMM_BACKEND=torch_async INFINILM_TP_AR_BACKEND=torch CACHELEN=16384 NBLOCKS=1024 MAXNEW=2048 MAXB=32 INFINILM_EXTRA_ARGS="--enable-graph" INFINI_COMPILE_MAX_SEQ=1024 INFINI_FA_INGRAPH=decode bash serve_infinilm_tp4.sh | tail -1
  log "DAY3-DONE (no graph config)"; exit 1
fi
NB=$(echo "$PICK" | sed -E 's/.*-nb([0-9]+)-.*/\1/'); MNBT=$(echo "$PICK" | sed -E 's/.*-mnbt([0-9]+)-.*/\1/'); MS=$(echo "$PICK" | sed -E 's/.*-ms([0-9]+)-.*/\1/')
if echo "$PICK" | grep -q -- '-torch$'; then AR=torch; else AR=libinfiniccl; fi
log "measurement chain: MODE=graph AR=$AR NB=$NB MNBT=$MNBT MAXSEQ=$MS fast=${INFINILM_FAST_LOAD:-0} LABEL=graph-$PICK"
MODE=graph AR=$AR NB=$NB MNBT=$MNBT MAXSEQ=$MS LABEL=graph-$PICK bash $G/t10_measure_chain.sh
log "DAY3-DONE"
