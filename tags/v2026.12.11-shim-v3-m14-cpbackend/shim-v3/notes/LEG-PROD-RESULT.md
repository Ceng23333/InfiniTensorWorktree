# LEG-PROD-RESULT.md — production-entry reference legs (campaign legs-prod-8b)

Date: 2026-12-09 23:04–23:26 +08:00 · Host: tj-112 (ssh alias tj-yklw) · Worktree: shim-v3
Operator request: run the BP and VL reference legs through their PRODUCTION entries and compare
hcTracer traces for profiling. Walls came exclusively from the autohelix observe tool
(BatchMode ssh wrap); traced runs are diagnostic-only (plain bash) and their walls are never
verdicts. Baselines pinned: baseline-bp-prod.json / baseline-vl-prod.json (campaign legs-prod-8b,
pin labels bp-prod-8b-p1 / vl-prod-8b-p1, goal threshold 38.6842 lower, tolerance 5%).

## 1. Headline walls (decode ms/tok, p50 over 10 sequential 128-tok requests)

| leg | wall (ms/tok) | vs BP-shell 29.07 | vs VL-shell 28.98 | vs CP 41.84 fid / 38.68 acc | accounting |
|---|---|---|---|---|---|
| BP-prod (InfiniLM inference_server.py, hybrid-graphfix, paged, port 8821) | **28.2404** | -2.9% | — | -32.6% / -27.0% | client-side streaming |
| VL-prod (vllm serve mars v0.30.0, port 8822) | **13.2895** | — | -54.1% | -68.2% / -65.7% | client-side streaming |
| BP shell fiducial (reference) | 29.07 | — | — | — | server-internal |
| VL shell fiducial (reference) | 28.98 | — | — | — | server-internal |
| CP pinned / accepted (reference) | 41.5519 / 38.6842 | — | — | — | server-internal |

Accounting caveat: shell fiducials used server-internal decode accounting; production legs use
client-side streaming accounting (decode = (e2e-ttft)/(tokens-1), p50). Treat ±5% cross-accounting
deltas as semantics, not regressions. The -54% VL gap is far outside that band and is a real stack
difference (see F-M9-25).

Both prod legs meet the pinned goal (lower, threshold 38.6842 = CP accepted wall): BP 28.2404 ✔,
VL 13.2895 ✔. Sanity gates passed on every citable run: 10 requests, 0 errors, exactly 1280
generated tokens (server-reported completion_tokens, include_usage).

Traced (diagnostic, not verdicts): BP-prod 34.2394 (+21.2% tracer inflation), VL-prod 14.0097
(+5.4%). Low VL inflation is itself evidence the multiproc knob worked (engine stayed in-process
under hcTracer).

## 2. Trace comparison (hcTracer api,stream; robust trimmed sums; tracer-inflated, RANKING-ONLY)

Normalized per token (1280 tok window; CP column is per decode step ≈ per token at batch 1,
from profile/m9cp_attribution.json, 294-step window). Do NOT read these as walls; category sums
overlap and hcLaunchKernel durations are HOST submit time (M7).

| category (ms/tok) | CP (ms/step) | shell BP | shell VL | BP-prod | VL-prod |
|---|---|---|---|---|---|
| sync_wait | **17.56** | 0.92 | ~0.00 | 0.74 | 0.62 |
| gemv/gemm (device) | **11.36** | 4.20 | 2.88 | 3.27 | 1.22 |
| host_launch_submit | **6.98** | 3.30 | 2.73 | 2.44 | 1.03 |
| graph_dispatch | **5.72** | — | — | — | 0.46 |
| elementwise (eager) | **5.22** | 1.09 | 0.29 | 0.84 | 0.11 |
| d2d copies (HTOA) | **3.68** | 0.70 | 0.31 | 0.55 | 0.25 |
| device-query storm | 1.35 | 0.39 | 0.36 | 0.29 | 0.24 |
| attention (flash fwd) | — | 0.28 | 0.26 | 0.25 | 0.07 |

Calls-per-token (launch-heaviness): CP gemv 502.4/step; BP-prod gemv 47.9, host launch 168.7,
sync 15.2; VL-prod gemv 10.0, host launch 91.8, sync 9.1, graph dispatch 2.3.
Events kept: BPprod 1,632,615; VLprod 1,810,405 (both >> 100k sanity floor). Shell legs for
continuity: m9cp_leg_BP_attr.json (2.10M), m9cp_leg_VL_attr.json (2.98M).

## 3. Findings

- **F-M9-24 (BP-prod trace gap, open):** BP-prod pays 2.44 ms/tok host_launch_submit +
  168.7 launches/tok under the tracer — ~3× VL-prod's 91.8 launches/tok — and remains eager
  (enable_graph=False in the shipped production entry; no graph_dispatch row at all). The BP
  production entry leaves a launch/dispatch-shaped gap of roughly the same magnitude as the
  gap to VL-prod (28.24 vs 13.29 wall). Candidate lever family: graph capture / launch batching
  in the InfiniLM production server (mirrors the CP campaign's L-stitch/L-roll evidence block).
- **F-M9-25 (VL shell fiducial underestimates the production entry by ~2.2×):** `vllm serve`
  (v0.30.0 mars) defaults to compiled graphs (inductor, cache-loaded) + FULL_AND_PIECEWISE CUDA
  graphs + prefix caching + chunked prefill; the shell-shaped VL leg ran the offline engine
  wrapper eager. 13.29 vs 28.98 ms/tok. Any future BP-vs-VL conclusions must state which entry
  point each number came from; "VL shell ≈ 29" is NOT the production VL number.
- **F-M9-26 (F-M9-22 replay-sync tax does not extend to the production stacks):** CP's
  17.56 ms/step sync_wait + 5.72 ms/step graph_dispatch (replay-sync pattern of the CP
  captured-paged server) has no counterpart in either production stack: BP-prod 0.74 ms/tok
  sync, VL-prod 0.62 ms/tok sync (0.46 graph dispatch, capture-time only). The F-M9-22
  conclusion — sync tax is a CP-server-specific pathology — holds against both production
  entries; neither inherits it.
- **F-M9-27 (probe accounting, fixed in tooling):** leg_stream_probe.py originally counted
  SSE content chunks; the BP production server only emits usage with
  stream_options.include_usage, and chunk counting undercounts tokens with empty detokenized
  text (1269/1280 sanity fail). Fixed: probe now requests include_usage (both stacks report
  exact completion_tokens) and sends request-level ignore_eos:true (vllm serve has no
  --ignore-eos CLI flag; BP uses its global --ignore-eos and ignores the request field).
  Gates unchanged (10 req / 0 err / exactly 1280 tok).
- **F-M9-28 (leg-script env bugs, fixed):** leg_bp_prod_observe.sh missed
  build/prefix/lib (libinfiniops.so import failure) — added to LD_LIBRARY_PATH keeping
  PYTHONPATH on the isolated ISO tree; `--device mars:0` → `--device mars` (device parser
  takes platform only). leg_vl_prod_observe.sh: env_v3.sh re-exports W to the xstream root,
  breaking the probe path — re-pinned W after the source. Backups: *.bak-fix1/*.bak-fix2.

## 4. Exact re-run commands

```bash
# clean check before ANY leg (must be empty)
ssh tj-yklw 'ps aux | grep -E "eval_8b|inference_server|vllm|VLLM::" | grep -v grep'

# BP-prod untraced wall (autohelix_observe; values {"BPprod_decode_ms_tok":"lower"}, timeoutMs 1800000)
ssh -o BatchMode=yes tj-yklw 'bash /private/zenghua/worktrees-xstream-20261207/shim-v3/tests/leg_bp_prod_observe.sh'
# VL-prod untraced wall (autohelix_observe; values {"VLprod_decode_ms_tok":"lower"})
ssh -o BatchMode=yes tj-yklw 'bash /private/zenghua/worktrees-xstream-20261207/shim-v3/tests/leg_vl_prod_observe.sh'

# traced (DIAGNOSTIC ONLY — never cite these walls)
ssh tj-yklw 'LEG_TRACE=1 bash /private/zenghua/worktrees-xstream-20261207/shim-v3/tests/leg_bp_prod_observe.sh'
ssh tj-yklw 'LEG_TRACE=1 bash /private/zenghua/worktrees-xstream-20261207/shim-v3/tests/leg_vl_prod_observe.sh'

# attribution
ssh tj-yklw 'cd /private/zenghua/worktrees-xstream-20261207/shim-v3 && LEG=BPprod /opt/conda/bin/python /tmp/m9cp_leg_peek.py'
ssh tj-yklw 'cd /private/zenghua/worktrees-xstream-20261207/shim-v3 && LEG=VLprod /opt/conda/bin/python /tmp/m9cp_leg_peek.py'
```

Baselines: /Users/ceng/Documents/deepseek-harness/InfiniTorch/leg-campaign/baseline-{bp,vl}-prod.json
(pin labels bp-prod-8b-p1 / vl-prod-8b-p1; reproduce via the autohelix baseline tool).

## 5. Honest limitations

- Sample: 10 sequential requests, one prompt template, single host, single GPU (tp 1);
  p50 over 10 is a weak tail statistic.
- Client-side vs server-internal accounting differs across leg families; ±5% is semantics.
- Tracer inflation: BP-prod +21.2%, VL-prod +5.4% wall; trace tables are ranking-only and
  host-submit durations are not device time (M7).
- VL-prod traced capture verified (1.81M kernel-class events in-process). The BP-prod trace
  covers api,stream of the eager server; no graph dispatch exists there by construction.
- CP column is per-step server-internal-window accounting from a different trace window
  (294 steps) — cross-table comparisons are directional.
- The pod served Qwen3-8B bf16 throughout; max_model_len 2048 (VL) / paged 4096 window (BP);
  probe forced 128 tokens, temperature 0, greedy.
