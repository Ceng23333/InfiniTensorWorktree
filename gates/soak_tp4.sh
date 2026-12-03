#!/bin/bash
# Soak the TP4 candidate (host-direct tj-189): mixed bursts + 8x determinism probe every 5 cycles, trap watchdog.
# Usage: soak_tp4.sh [seconds=1800]
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
DURATION=${1:-1800}
L=$G/logs/soak-tp4; mkdir -p "$L"
SLOG=$G/logs/serve-infinilm-tp4.log
start=$(date +%s); cycle=0
echo "soak start $(date '+%F %T') duration=${DURATION}s" >> "$L/soak-summary.txt"
while [ $(( $(date +%s) - start )) -lt "$DURATION" ]; do
  cycle=$((cycle+1))
  "$PY" "$G/soak_client.py" --url http://127.0.0.1:8300 --cycle "$cycle" --out "$L/soak-cycles.jsonl" --prompt-file "$G/amplified_prompt.txt" >/dev/null 2>&1
  rc=$?
  if [ $((cycle % 5)) -eq 0 ]; then
    "$PY" "$G/soak_client.py" --url http://127.0.0.1:8300 --cycle "$cycle" --golden --out "$L/soak-cycles.jsonl" --prompt-file "$G/amplified_prompt.txt" >/dev/null 2>&1
    grc=$?; [ $grc -ne 0 ] && rc=$grc
  fi
  traps=$(grep -acE 'Aborted|core dumped|IllegalAddress|AcceleratorError|memory violation|hcError' "$SLOG" 2>/dev/null)
  alive=$(curl -s -m 8 http://127.0.0.1:8300/v1/models 2>/dev/null | grep -c infinilm)
  echo "$(date '+%T') cycle=$cycle client_rc=$rc traps=$traps alive=$alive" >> "$L/soak-summary.txt"
  if [ "$alive" = 0 ]; then echo "SERVER-DOWN at cycle $cycle" >> "$L/soak-summary.txt"; break; fi
  if [ "$traps" != 0 ]; then echo "TRAP-DETECTED at cycle $cycle (traps=$traps)" >> "$L/soak-summary.txt"; break; fi
  sleep 3
done
echo "soak end $(date '+%T') cycles=$cycle" >> "$L/soak-summary.txt"
tail -3 "$L/soak-summary.txt"
