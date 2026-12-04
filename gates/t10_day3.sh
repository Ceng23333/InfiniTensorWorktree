#!/bin/bash
# t10: Day-3 driver. Waits for the Day-2 chain (restores the standing state), stops it, runs the TP8 capture matrix,
# picks the first PASSING config by priority (m7 m5 m4 m3 m1 m6 m2) and runs the measurement chain with it (graph mode).
# A run passes when rc=0, 1 response, 0 traps and a device_segments= line. If none passes: restore + stop.
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
cd $G
D2=$L/t10_day2_chain.out
for i in $(seq 1 1440); do pgrep -f t10_day2_chain.sh >/dev/null || break; sleep 10; done
pgrep -f t10_day2_chain.sh >/dev/null && { echo "day2 chain still running after 240 min"; exit 1; }
D=$(ls -td $G/artifacts/int8-235b-2026* | head -1); echo "day2 ledger tail:"; tail -3 $D/LEDGER.md | cut -c1-200
L3=$L/t10_day3_driver.log; exec >> $L3 2>&1
echo "[$(date '+%T')] DAY3 START"
bash stop_candidate.sh | tail -1; bash stop_baseline.sh | tail -1
for i in $(seq 1 60); do busy=$(ht-smi | grep -oE '[0-9]+/65536 MiB' | awk -F/ '$1>3000{c++} END{print c+0}'); [ "$busy" = 0 ] && break; sleep 5; done
echo "[$(date '+%T')] GPUs busy=$busy"
bash $G/t10_capture_matrix.sh
M=$(ls -td $G/artifacts/int8-235b-capture-* | head -1); echo "[$(date '+%T')] matrix ledger: $M/LEDGER.md"; cat $M/LEDGER.md | cut -c1-330
PICK=""
for k in m7 m5 m4 m3 m1 m6 m2; do
  line=$(grep -a "^\[.*\] $k-" $M/LEDGER.md | tail -1)
  if echo "$line" | grep -q 'rc=0 ' && echo "$line" | grep -q 'resp=1 ' && echo "$line" | grep -q 'traps=0 ' && echo "$line" | grep -q 'device_segments='; then
    PICK=$(echo "$line" | sed -E 's/.*\] (m[0-9]-[a-z0-9-]+):.*/\1/'); break; fi
done
echo "[$(date '+%T')] PICK=$PICK"
if [ -z "$PICK" ]; then
  echo "[$(date '+%T')] no graph config passed -> restore standing state and stop"
  bash serve_vllm_tp4_locked.sh | tail -1
  INFINILM_MARS_GEMM_BACKEND=torch_async INFINILM_TP_AR_BACKEND=torch CACHELEN=16384 NBLOCKS=1024 MAXNEW=2048 MAXB=32 INFINILM_EXTRA_ARGS="--enable-graph" INFINI_COMPILE_MAX_SEQ=1024 INFINI_FA_INGRAPH=decode bash serve_infinilm_tp4.sh | tail -1
  echo "[$(date '+%T')] DAY3-DONE (no graph config)"; exit 1
fi
NB=$(echo "$PICK" | sed -E 's/.*-nb([0-9]+)-.*/\1/'); MNBT=$(echo "$PICK" | sed -E 's/.*-mnbt([0-9]+)-.*/\1/'); MS=$(echo "$PICK" | sed -E 's/.*-ms([0-9]+)-.*/\1/')
if echo "$PICK" | grep -q -- '-torch$'; then AR=torch; else AR=libinfiniccl; fi
echo "[$(date '+%T')] measurement chain: MODE=graph AR=$AR NB=$NB MNBT=$MNBT MAXSEQ=$MS LABEL=graph-$PICK"
MODE=graph AR=$AR NB=$NB MNBT=$MNBT MAXSEQ=$MS LABEL=graph-$PICK bash $G/t10_measure_chain.sh
echo "[$(date '+%T')] DAY3-DONE"
