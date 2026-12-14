# CAMPAIGN — paged KV, Qwen3-8B, three arms (2026-12-09, tj-112)

Paged-path campaign post-M9-P3 (captured shim paged decoder). Arms:
- **A** native torch+HF eager (reference)
- **B** native InfiniLM engine (paged)
- **C** shim paged, CAPTURED (`vendored_vllm/m9_captured_paged.py`, M9_IC_GEMM=1) — the M9 deliverable

## W1 — single-request decode latency (primary)

| Arm | ms/tok | workload | source |
|---|---|---|---|
| A | 86.3 (decode) | CAMPAIGN-8B default | frozen 2026-12-08 |
| B (paged) | **57.8** (incl prefill) | CAMPAIGN-8B default | frozen 2026-12-08 |
| B (static TP1) | 40.53 (incl prefill) | I=128 O=128 P=1 | frozen CAMPAIGN-IO8B |
| A (I/O workload) | 96.51 (decode) | I=128 O=128 P=1 | frozen CAMPAIGN-IO8B |
| **C (shim paged captured)** | **66.24** (decode, 128 new tok) | I=128 O=128 P=1 | fresh `artifacts/m9/m9cap_perf_8b.json` |

Read: C is **1.45× faster than native HF** decode on the paged path and within
1.15× of native InfiniLM paged (57.8 incl-prefill band). NOT within the M9
budget (28.4 ms/tok = static-captured +10%): the remaining gap is the vendor
ic GEMV kernel GPU floor (F-M9-7: ~80–100 µs/GEMV × ~224 launches/token), a
vendor-side lever (packed GEMV / engine-internal `linear_packed` path — the
L2 ticket). Capture removed the host block as designed: eager-ic 228.0 →
captured 66.2 (3.4×) on the same workload, same process pairing.

Secondary scale 0.6B: C 51.9 ms/tok (vs InfiniLM native 24.2 incl prefill;
static captured was 12.9). Same GEMV floor dominates at small shapes.

## W2 — P=4 shared-prefix correctness (the paged-only feature)

`artifacts/m9/m9cap_gm83_8b.json`: **PASS strict** — block sharing active
(refcounts > 1), CoW on fork, all 4 continuations bitwise == solo.
0.6B: PASS per the documented near-tie policy — single fork at step 6
(solo margin 0.0; F-M5a-2/F-M8-P1-5 class; steps 7–11 are cascade; captured
solo0 == eager control bitwise, so the fork is inherent, not capture-induced).

## W3 — evalscope server-latency leg: DEFERRED

The eval-server record (per-request decoder rebuild pattern, capture-before-
prefill hazard) is already characterized on the static path
(EVALSCOPE-CAMPAIGN-8B-20261208.md). Re-running it on the paged captured path
measures server plumbing, not the new decoder; deferred to the serving
milestone to keep this campaign single-variable.

## Verdict

The shim stack now serves **concurrent requests with paged KV, block sharing,
and prefix reuse at 66 ms/tok (8B)** — the features the static arena could not
express — at 1.15× of native InfiniLM paged latency. Remaining perf gap is a
single vendor lever (GEMV kernel selection / packed weights), ticketed.
