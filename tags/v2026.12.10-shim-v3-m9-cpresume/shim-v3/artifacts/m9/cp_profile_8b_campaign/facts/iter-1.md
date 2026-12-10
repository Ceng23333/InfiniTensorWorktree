# iter 1 — L-roll — ACCEPT

- **Lever**: L-roll — rolling contiguous KV scratch
  (`vendored_vllm/m9_captured_paged.py`, diff `b62e7718` → `242f1751`, +58/−6)
- **Mechanism**: per-(request, layer) decoder-owned contiguous K/V scratch,
  extended by ONE 2 KB row copy per step (per tensor); rebuilt with the
  IDENTICAL `index_select` bytes on any table change (first step after
  prefill, new block, CoW, fork). Downstream ops see the same shape/strides/
  bytes → F-M9-5 N/stride sensitivity untouched; scratch never aliases the
  pool (F-M8-P1-3). L3 contract untouched.
- **Attribution (V-trace, tracer-inflated, ranking-only)**:
  gather indexSelect 1.44 ms/step ×73/step + H2D table staging inside
  memcpy_api 2.36 ms/step + their launch submits inside host 8.83 ms/step.
  top_path chosen with mechanism-match note (L-stitch ranked first
  mechanically; its evidence block is the eager-op launch stream L-roll
  shrinks).
- **Constraints** (yaml order, both with the lever loaded):
  1. gm82 8B stream parity — **PASS** (`verdict: True`, bitwise vs native HF,
     matches eager-ic baseline; artifacts/m9/m9cap_gm82_8b.json)
  2. tree sanity — **PASS**
- **Metrics** (autohelix_observe vs pinned baseline `4bb60e17`, evalscope
  CP-leg p50, 10 req × 128 steps):
  - before: **43.3267** ms/tok (18:28)
  - after: **38.6788** ms/tok (18:31)
  - delta: **−4.6479 ms/tok (−10.7%)** — gate (max +2% regression) PASS; diff kept
- **Notes**: the measured win exceeds the tracer-attributed ~2–2.6 ms/step —
  excess plausibly from removed launch submits + queue backpressure + the
  per-layer H2D table staging (visible indirectly). V-trace re-run scheduled
  per plan §1.5 (move ≥ 1 ms/tok → rankings shift).
- **Goal**: 38.68 vs 28.98 — not met; loop continues (7 iters left).
