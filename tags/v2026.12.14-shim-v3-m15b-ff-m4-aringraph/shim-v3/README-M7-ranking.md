# M7 CONFIDENT RANKING — hcTracer + InfiniProfiler attribution (2026-12-08)

Replaces the inferred ranking in README-M7. Method: `hcTracer -t api,stream`
over the 0.6B captured-decode gate (`logs/postfix/m7trace_run.log`, trace
`tracer_out_20261208152833/m7trace-274043.json`, 66,976 events), replay
window isolated after the last `hcGraphInstantiate`, 7 decode steps,
attribution via InfiniProfiler (`artifacts/m7_iprofile.json`,
`m7_itiming.json`, evidence mode EXCLUSIVE_UNION_WITH_EXPLICIT_CORRELATION).
All numbers are ms per decode token. The earlier README-M7 ranking that was
inferred from host-only residuals is superseded by this table.

## Confirmed per-token cost ranking (0.6B, captured path)

| Rank | Cost | ms/tok | Evidence |
|---|---|---|---|
| 1 | **Eager per-op kernel launches** — `hcLaunchKernel` host submit, ×1825 (≈260/token: rope math, mask fill, embedding, argmax, lm_head) | **11.28** | trace host API |
| 2 | **Device wait** — `hcStreamSynchronize`, ×195 | **8.15** | trace host API (overlaps device exec) |
| 3 | **Device kernel execution** — total ≈ **8.1 ms/tok**: bf16 GEMV/GEMM (lm_head + projections) 6.1; ic RmsNorm+Copy 0.6; torch elementwise (rope/mask) 0.6; rest 0.8 | **8.1** | trace stream events |
| 4 | **Stream-create churn** — `hcStreamCreateWithPriority` ×96 inside the replay window | **6.12** | trace host API — unexpected; stream creation per step/layer, fixable |
| 5 | **Graph replay dispatch** — `hcGraphLaunch` ×224 | **0.64** | cheap ✓ (M4 capture works as designed) |
| 6 | **Device-query storm** — `hcGetDevice` ×15,855 (≈2,264/token!) | **0.54** | cheap each, absurd volume — shim/runtime query loop to fix |

## What this confirms / overturns vs the inferred ranking
- CONFIRMED: captured graph replay dispatch is cheap (0.64 ms/tok) — segment
  fusion is NOT the top lever anymore; the stitch's **individual torch op
  launches** are.
- OVERTURNED: "rope math dominates the stitch" — the cost is the *launch count*
  (1825 hcLaunchKernel/token), not the rope arithmetic itself (device
  elementwise total is only 0.6 ms/tok). Batching/capturing the stitch ops
  beats optimizing their math.
- NEW FINDING (rank 4): stream-create churn ×96/window (~14/token) — the
  coordinator/decoder creates streams per layer per step; caching streams
  removes ~6 ms/tok outright.
- NEW FINDING (rank 6): hcGetDevice query storm ~2,264/token — trivial per
  call but pure overhead; cache the device handle.

## Closure plan, revised (fact-ranked)
1. Kill stream-create churn (cache streams) → ~6.1 ms/tok, trivial fix.
2. Capture the eager stitch ops (rope/append/mask/embedding/tail) into the
   per-layer segments or a stitch graph → removes most of the 11.3 ms/tok
   launch cost (down to a handful of graph replays + tiny eager residue).
3. Cache device handle (rank 6) → ~0.5 ms/tok.
Combined potential: ~18 ms/tok off the current 38.4 → sub-24, i.e. **at or
below InfiniLM native (24.2) at 0.6B** — without touching segment granularity.
32B (54.8% eager fraction) scales similarly; a hcTracer run at 32B/56L is the
confirmation step.
