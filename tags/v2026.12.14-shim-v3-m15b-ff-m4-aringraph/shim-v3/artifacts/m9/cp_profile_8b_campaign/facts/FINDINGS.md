# FINDINGS — cp-profile-8b (CP captured paged decoder, Qwen3-8B, P=1)

Campaign: AutoHelix soft-harness, 2 accepted source levers, 0 parity breaks.
**41.5519 → 38.6842 ms/tok decode p50 (−6.9%)**; goal ≤28.98 (reference-leg
parity) NOT met — vendor floors quantified. Loop stopped at 2/8 iterations
(plateau discipline). Ship = human decision.

## Levers

| iter | lever | mechanism | result |
|---|---|---|---|
| 1 | L-roll (accept) | rolling contiguous KV scratch: per-(req,layer) decoder-owned scratch, one 2 KB row copy per step; identical-bytes index_select rebuild on table change | **43.33 → 38.68 (−10.7%)**; V-trace verified gather 1.44→0.02 ms/step |
| 2 | L-appbatch (accept, tie) | pre-sliced contiguous copy_ append targets; roll extend from rope rows | 38.6788 → 38.6842 (noise) — appends were already single bridge copies |

Bitwise safety: gm82 8B captured stream == native HF **bitwise** with every
lever loaded (also == eager-ic baseline).

## New findings

- **F-M9-22 — per-segment replay sync tax (vendor/runtime)**: ~150–200
  hcStreamSynchronize per decode step, median 98 µs each; every sync within
  0–4 graph launches of the previous → the InfiniRT segmented-graph replay is
  synchronous per segment (290/step). Probes prove the eager stitch is NOT the
  source (0 python-visible syncs inside any segment _run; count invariant
  across write-site variants; only ~9.4/step sync_stream + ~9.4/step
  torch.cuda.synchronize are python-visible). 17.5 ms/step traced — the
  largest remaining block. Ticket: batched/async segment replay or
  whole-layer graph.
- **F-M9-23 — hcTracer toolchain gotchas**: raw trace ts/dur in NANOSECONDS;
  ring truncation mid-run (~292 of 1280 steps captured); pathological dur
  outliers poison sums (use per-name median + trimmed sum).

## Vendor floors (why the goal needs tickets, not python levers)

| block | ms/step (traced, ranking-only) | ticket |
|---|---|---|
| per-replay sync tax | 17.5 | F-M9-22 (new) |
| GEMV kernel floor | 10.9 | Ask 1 (known) |
| graph dispatch (290/step) | 5.7 | same granularity as F-M9-22 |
| eager attention ops (F-M9-5-pinned) | ~7 | bitwise contract |

Remaining python-reachable levers: < 2 ms/tok combined.
