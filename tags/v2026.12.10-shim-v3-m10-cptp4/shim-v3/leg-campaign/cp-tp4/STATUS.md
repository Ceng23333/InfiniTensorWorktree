# STATUS — cp-tp4-profile-8b (CP TP=4 leg, AutoHelix soft-harness campaign)

Updated: 2026-12-10 16:20 (+08:00) — **GOAL MET, loop STOPPED (surpass_stop)**

## Objective

Profile the CP TP=4 leg by AutoHelix iterations and drive
`cp_tp4_decode_ms_tok` (p50 per-step decode wall of the CapturedTP4 harness,
cards 4-7) toward **Gate ≤ 33.79** (BP-TP4 parity, the strongest TP4
reference). Baseline tree = tag `v2026.12.10-shim-v3-m9-cpresume`
(vendored_vllm/m9_tp4_captured.py md5 `5c4a66928d2cff0bb241710006310522`).
Ship = human decision; no landing/retag from this campaign.

## Result

| stage | ms/tok (p50 step) | vs baseline |
|---|---|---|
| baseline (tag tree) | 154.64 | — |
| iter-1 L-capstream | 65.69 | −57.5% |
| **iter-2 L-capattn** | **22.36** | **−85.5%** |

Goal ≤ 33.79 **MET** (4.6× faster than BP-TP4 parity on this harness/metric;
note the metric is the harness p50 per-step wall at 32 tokens, not a
served-latency benchmark — promotion review must say so).

## Contract (unchanged)

- Runner: `tests/m9tp4_runner.py` (canonical harness + instrumentation only).
  Gates: captured == TP4-eager bitwise (in-process), votes match.
- Observe: `tests/m9tp4_observe.sh` → `##autohelix[cp_tp4_decode_ms_tok=<p50>]`.
- Constraints: `tests/m9tp4_constraint.sh` — C1 scope, C2 parity on an
  INDEPENDENT workload (alt prompt, 64 tok, stream identical to pre-lever
  reference), C3 tooling md5s.
- Baseline: pinned 154.6394, tol 10%, integrity d6b14321… (local
  cp-tp4/baseline.json). Scope: {vendored_vllm/m9_tp4_captured.py,
  vendored_vllm/m9_tp4_model.py}. Budget 6; **2 spent**.

## Findings

- **F-TP4-3 (root cause of the 154.6 baseline)**: torch.cuda.graph's
  class-level default capture stream bound to rank0's device → ranks 1–3
  captured EMPTY graphs → whole-rank eager fallback. Fixed by iter-1
  (per-rank capture stream): 154.6 → 65.7.
- **F-TP4-1**: pre-AR `torch.cuda.synchronize` is device-wide; rank0's
  ar_sync (97 ms/step) was pacing on the eager ranks. Collapsed to ~10 ms
  once all ranks captured.
- **F-TP4-5 (residual host floor)**: with all gA/gB/gC captured, the eager
  exact-S attention dispatch dominated: 52.8–53.2 ms/step host on every
  rank vs 16.7 ms device. Fixed by iter-2 (L-capattn): 65.7 → 22.36.
- **F-TP4-4 (noise)**: run-level regime shifts (fast ~149 / mid ~160 / slow
  ~176 ms in the baseline regime); NUMA pinning not adopted. The post-lever
  regime is far tighter (steady-state 21.5–24 ms).
- **F-TP4-2 (tooling)**: hcTracer incompatible with the 4-thread harness;
  attribution done by in-process instrumentation (D-series probes).
- **F-TP4-6 (known cost)**: L-capattn's lazy build lands in decode step 1
  (one-time 24.68 s). Follow-ups: pre-build at startup; build from the seed
  watermark (currently builds s 0..70, replays only s0..).

## Iterations

| iter | lever | kind | verdict | before | after | md5 after |
|---|---|---|---|---|---|---|
| 1 | L-capstream | source | accept | 154.64 | 65.69 | 3f9d1547… |
| 2 | L-capattn | source | **surpass_stop** | 65.69 | **22.36** | 425aded7… |

Ledger: `cp-tp4/ledger.jsonl` (autohelix_trace) + host copy. Notes:
`iters/iter-1.md`, `iters/iter-2.md`. Rank vertex:
`profile/autohelix_request.json`, `profile/m9tp4_attribution.json`.

## NEXT (human decisions)

- Ship/land/retag: **human** (R7). Review should weigh F-TP4-6 (24.7 s
  first-step warm-up) before any served-latency claim.
- Optional follow-up levers if a lower wall is still wanted: L-capattn
  pre-build (removes F-TP4-6; wall-neutral), L-syncscope (ar_sync ~10 ms
  residual; needs hccl-ordering safety proof), L-gilhost (residual ~22 ms vs
  ~28 ms device-floor estimate → step is now essentially device-bound).
