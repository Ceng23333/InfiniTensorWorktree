
---

# TRACE DIFF — InfiniLM native vs shim captured decode, 0.6B (2026-12-08)

Method: hcTracer `-t api,stream` on both arms (InfiniLM
`tracer_out_20261208164621/m7ilmb-280583.json`, shim
`tracer_out_20261208152833/m7trace-274043.json`), decode windows isolated
(after weight-load HTOD burst / after last hcGraphInstantiate). NOTE: trace
`dur` units are ns; `hcLaunchKernel` "durations" include submit+backpressure
and were reclassified as HOST cost. Corrected true device-kernel totals:
InfiniLM **5.24 ms/tok**, shim **8.15 ms/tok** (the earlier 16.97/19.43
figures included the mis-binned hcLaunchKernel host time).

## Per-token diff (0.6B decode)

| Item | InfiniLM | Shim | Gap |
|---|---|---|---|
| True device kernels | 5.24 | 8.15 | +2.9 shim |
| — GEMV kernels | **1.03** (b16gemvt) | **6.01** (b16gemvn ×4) | **+5.0 shim** ⚠️ |
| — fused vendor kernels (FusedAddRmsNorm 0.38, RotaryEmbedding 0.31) | 0.69 | none (separate ops) | +0.7 shim |
| — CopyKernel / elementwise / rest | 3.5 | 2.4 | −1.1 (shim cheaper) |
| Host: hcStreamSynchronize | 2.09 (×36) | **8.15** (×195) | +6.1 shim |
| Host: hcStreamCreateWithPriority | 0 | **6.12** (×96) | +6.1 shim ⚠️ |
| Host: hcGetDevice | 0 | **0.54** (×15,855; 2,265/tok) | +0.5 shim |
| Host: hcDeviceSynchronize | 2.09 (×36) | 0.08 (×23) | −2.0 |
| Kernel launches | 1022/tok | 706/tok | InfiniLM launches MORE (C++ loop, cheap) |
| Wall | 24.2 (incl prefill) | 38.4 | gap ≈ 14 |

## Fact-based gap attribution (shim 38.4 → InfiniLM 24.2, gap ≈ 14 ms/tok)
1. **hcStreamSynchronize + hcStreamCreate**: 14.3 ms/tok vs InfiniLM 2.1 —
   the shim pays sync-wait + per-step/layer stream creation the engine does
   not. Largest single lever (syncs overlap device work, but the stream
   CREATES are pure overhead).
2. **GEMV kernel choice**: shim's b16gemvn path is 6.01 ms/tok vs InfiniLM's
   b16gemvt 1.03 — a 5.0 ms/tok DEVICE gap from kernel/orientation selection
   (InfiniLM keeps (out,in) layout → transposed GEMV). Candidate: probe
   ic GEMV orientation / HCBLASLt kernel selection.
3. Fused vendor kernels exist (FusedAddRmsNorm, RotaryEmbedding) that the
   shim could call via ic ops instead of separate norm+rot+copy launches.
4. hcGetDevice storm (2,265/tok) — 0.5 ms/tok, trivial but sloppy.

InfiniLM also launches more kernels/tok (1022 vs 706) yet pays less host
cost — its engine loop dispatches from C++ without Python per-op overhead,
confirming the earlier finding that the shim's remaining gap is host-side
dispatch/visibility, not kernel math.
