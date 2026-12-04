#!/bin/bash
# CAMPAIGN GATE (tj-189, host-direct): Mooncake-trace aiperf on the re-locked vLLM TP4 (:8400, GPUs 0-3) then InfiniLM TP4
# (:8300, GPUs 4-7), both at 16k ctx. PASS = zero request errors both + zero traps + alive + golden probe.
# Reports output-token-throughput ratio (candidate/vLLM) 鈥?the promotion precondition is >= 0.50.
source /root/zenghua/qwen3-transfer/worktree/gates/gate_env.sh
GD=$G/artifacts/mooncake-gate-20261203; mkdir -p "$GD"
SLOG=$L/serve-infinilm-tp4.log
TRACE=${1:-$G/traces/mooncake_gate_p10_120s_s5.jsonl}
REPORT=$GD/GATE_REPORT.md
CPID=$(cat "$L/serve-infinilm-tp4.pid" 2>/dev/null)
{
  echo "# Mooncake-trace aiperf GATE 鈥?tj-189 鈥?$(date '+%F %T')"
  echo "trace: $(basename "$TRACE")  ($(wc -l < "$TRACE") requests)"
  echo "baseline: $(curl -s -m 5 http://127.0.0.1:8400/v1/models | head -c 80)"
  echo "candidate: $(curl -s -m 5 http://127.0.0.1:8300/v1/models | head -c 80)"
  echo "candidate cmdline: $(tr '\0' ' ' < /proc/$CPID/cmdline 2>/dev/null | grep -oE -- '--max-batch-size [0-9]+|--max-cache-len [0-9]+|--num-blocks [0-9]+|--max-new-tokens [0-9]+|--enable-graph|--tp [0-9]+' | tr '\n' ' ')"
  echo "candidate env: $(tr '\0' '\n' < /proc/$CPID/environ 2>/dev/null | grep -E '^(INFINILM_MARS_GEMM_BACKEND|INFINILM_TP_AR_BACKEND|INFINILM_MARS_MOE_BACKEND|INFINI_FA_INGRAPH|INFINILM_EXTRA_ARGS|INFINI_RT_CAPTURE_MODE)=' | tr '\n' ' ')"
} > "$REPORT"
SSE=$(curl -s -N -m 60 http://127.0.0.1:8300/v1/chat/completions -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":4,\"temperature\":0,\"stream\":true}" | head -c 60)
case "$SSE" in *data:*) STREAM=1;; *) STREAM=0;; esac
echo "candidate streaming probe: $( [ "$STREAM" = 1 ] && echo SSE-OK || echo 'NO-SSE -> gate runs non-streaming on both')" | tee -a "$REPORT"
echo "=== gate run 1/2: vLLM re-locked TP4 ===" | tee -a "$REPORT"
bash "$G/mooncake_gate.sh" vllm-tp4 http://127.0.0.1:8400 "$TRACE" "$STREAM" | tee -a "$REPORT"
echo "=== gate run 2/2: InfiniLM TP4 ===" | tee -a "$REPORT"
bash "$G/mooncake_gate.sh" infinilm-tp4 http://127.0.0.1:8300 "$TRACE" "$STREAM" | tee -a "$REPORT"
traps=$(grep -acE 'Aborted|core dumped|IllegalAddress|AcceleratorError|memory violation|hcError' "$SLOG" 2>/dev/null)
alive=$(curl -s -m 8 http://127.0.0.1:8300/v1/models 2>/dev/null | grep -c infinilm)
echo "post-run: candidate traps=$traps alive=$alive" | tee -a "$REPORT"
# Determinism probes. F13 (2026-12-03, tj-189): batched LONG-prompt processing has run-to-run near-tie noise on THIS platform for
# BOTH engines (vLLM diverged 1/2, InfiniLM 2/2 at 8x572-tok), so the amplified 8x identity is reported but not required.
# The STRICT check is 8x the 20-token sky prompt (stable 8/8 on both engines) 鈥?the same text as the b1 golden.
echo "=== post-run determinism: 8x SHORT prompt (strict) ===" | tee -a "$REPORT"
"$PY" "$G/ident8.py" http://127.0.0.1:8300 - | tee -a "$REPORT"; grc=${PIPESTATUS[0]}
echo "=== post-run determinism: 8x amplified 564-tok (informational, F13) ===" | tee -a "$REPORT"
"$PY" "$G/soak_client.py" --url http://127.0.0.1:8300 --cycle 999 --golden --out "$GD/post_gate_probe.jsonl" --prompt-file "$G/amplified_prompt.txt" | cut -c1-200 | tee -a "$REPORT"; grc_amp=${PIPESTATUS[0]}
echo "amplified probe rc=$grc_amp (0 = 8/8 identical; informational on this stack)" | tee -a "$REPORT"
"$PY" - "$GD" "$traps" "$alive" "$grc" "$grc_amp" <<'PY' | tee -a "$REPORT"
import json, sys, os
gd, traps, alive, grc, grc_amp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
def load(l):
    p = os.path.join(gd, l + ".summary.json")
    return json.load(open(p)) if os.path.exists(p) else None
v, c = load("vllm-tp4"), load("infinilm-tp4")
ok = v is not None and c is not None
gate = ok and (v.get("error_count") or 0) == 0 and (c.get("error_count") or 0) == 0 and traps == 0 and alive == 1 and grc == 0
ratio = (c["output_tok_per_s"] / v["output_tok_per_s"]) if ok and v.get("output_tok_per_s") else None
ratio_r = (c["request_per_s"] / v["request_per_s"]) if ok and v.get("request_per_s") else None
lines = ["", "## VERDICT", "GATE (zero errors + zero traps + alive + 8x short-prompt identical): **%s**" % ("PASS" if gate else "FAIL"),
         "errors: vllm=%s infinilm=%s | traps=%s alive=%s short_identical_rc=%s amplified_identical_rc=%s" % (v and v.get("error_count"), c and c.get("error_count"), traps, alive, grc, grc_amp)]
if ratio is not None:
    lines += ["output-token-throughput ratio candidate/vLLM: **%.3f** (promotion precondition >= 0.50: %s)" % (ratio, "MET" if ratio >= 0.5 else "NOT MET"),
              "request-throughput ratio: %.3f" % ratio_r,
              "out tok/s: vllm=%.1f infinilm=%.1f | in tok/s: vllm=%.0f infinilm=%.0f" % (v["output_tok_per_s"], c["output_tok_per_s"], v["input_tok_per_s"] or 0, c["input_tok_per_s"] or 0),
              "latency p50 ms: vllm=%.0f infinilm=%.0f | ttft p50 ms: vllm=%.0f infinilm=%.0f" % (v["request_latency_ms_p50"], c["request_latency_ms_p50"], v.get("ttft_ms_p50") or 0, c.get("ttft_ms_p50") or 0)]
open(os.path.join(gd, "VERDICT.json"), "w").write(json.dumps({"gate_pass": bool(gate), "ratio_out_tok": ratio, "ratio_req": ratio_r, "traps": traps, "alive": alive, "short_identical_rc": grc, "amplified_identical_rc": grc_amp}, indent=1))
print("\n".join(lines))
PY
echo "[$(date '+%T')] GATE DONE -> $REPORT"

