#!/bin/bash
# P3 campaign (tj-189, host-direct): matched cells on vLLM (:8400) and InfiniLM (:8300). Cells sequential; candidate gets
# golden probes + trap watchdog. Usage: campaign.sh [engines="vllm infinilm"]
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
A=${CAMPAIGN_DIR:-$G/artifacts/campaign-20261203}; mkdir -p "$A"
ST=${SERVE_TAG:-tp4}   # serve_infinilm_tp4.sh (default) or serve_infinilm_tp8.sh (235B)
SLOG=$L/serve-infinilm-$ST.log
SPID=$L/serve-infinilm-$ST.pid
ENGINES=${1:-"vllm infinilm"}
AMP=$G/amplified_prompt.txt
SHORT_PROMPT="Briefly explain why the sky is blue during the day."
printf '%s\n' "$SHORT_PROMPT" > "$A/short_prompt.txt"
cell() {  # engine load
  local eng=$1 load=$2 url port
  if [ "$eng" = vllm ]; then url=http://127.0.0.1:8400; else url=http://127.0.0.1:8300; fi
  local d=$A/$eng-$load; mkdir -p "$d"
  local t0=$(date +%s)
  case $load in
    seq32)   "$PY" "$G/bench_seq.py" "$url" 32 > "$d/bench_seq.txt" 2>&1 ;;
    seq32s)  "$PY" "$G/bench_seq.py" "$url" 32 "$A/short_prompt.txt" > "$d/bench_seq.txt" 2>&1 ;;
    P8)      for r in 1 2 3 4; do "$PY" "$G/soak_client.py" --url "$url" --model "${MODEL_NAME:-Qwen3-30B-A3B-Instruct-2507}" --cycle $((r+100)) --out "$d/burst.jsonl" --prompt-file "$AMP" >/dev/null 2>&1; done ;;
    P32)     "$PY" "$G/burst_fixed.py" --url "$url" --model "${MODEL_NAME:-Qwen3-30B-A3B-Instruct-2507}" --concurrency 32 --rounds 3 --max-tokens 32 --prompt "$SHORT_PROMPT" --out "$d/burst32.json" ;;
  esac
  local dt=$(( $(date +%s) - t0 ))
  local traps=0; [ "$eng" = infinilm ] && traps=$(grep -acE 'Aborted|core dumped|IllegalAddress|AcceleratorError|memory violation' "$SLOG")
  echo "$(date '+%T') cell $eng-$load done in ${dt}s traps=$traps" | tee -a "$A/campaign.log"
  [ "$traps" != 0 ] && { echo "TRAP in $eng-$load -> aborting campaign" | tee -a "$A/campaign.log"; exit 1; }
}
golden() { "$PY" "$G/soak_client.py" --url http://127.0.0.1:8300 --cycle $1 --golden --out "$A/golden.jsonl" --prompt-file "$AMP" | cut -c1-160; }
{
  echo "# Campaign $(date '+%F %T') — tj-189 — cells: seq32s (short/32 greedy x32), seq32 (amplified ~600-in/32 x32), P8 (mixed burst x4 rounds), P32 (32 concurrent short/32 x3)"
  echo "vLLM: $(curl -s -m 5 http://127.0.0.1:8400/v1/models | grep -oE '"max_model_len":[0-9]+')  InfiniLM: $(tr '\0' ' ' < /proc/$(cat "$SPID")/cmdline 2>/dev/null | grep -oE -- '--max-batch-size [0-9]+|--max-cache-len [0-9]+|--enable-graph|--tp [0-9]+' | tr '\n' ' ') env=$(tr '\0' '\n' < /proc/$(cat "$SPID")/environ 2>/dev/null | grep -E '^(INFINILM_MARS_GEMM_BACKEND|INFINILM_MARS_MOE_BACKEND|INFINILM_TP_AR_BACKEND|INFINILM_EXTRA_ARGS)=' | tr '\n' ' ')"
} > "$A/README.md"
for eng in $ENGINES; do
  [ "$eng" = infinilm ] && { echo "pre-cell golden:"; golden 900; }
  for load in seq32s seq32 P8 P32; do cell $eng $load; done
  [ "$eng" = infinilm ] && { echo "post-cell golden:"; golden 901; }
done
"$PY" "$G/campaign_report.py" "$A" | tee "$A/campaign_matrix.md"
echo "[$(date '+%T')] CAMPAIGN DONE"
