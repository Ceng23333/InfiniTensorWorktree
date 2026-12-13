# FINDINGS — campaign shim-profile-8b (AutoHelix, tj-112, 2026-12-12)

Vertex-anchored findings; acceptance discipline untouched (unprofiled walls gate,
attribution is diagnostic). Numbers client-side family unless noted.

## Headline

- **Native paged TP4 baseline (family anchor, operator-pinned): 18.883 ms/tok**
  (R2′ recipe, in-band). Shim seam leg: **182.19 ms/tok** (TP1 fallback) →
  **9.6× the native family anchor**; goal `≤ 20.77` (native ×1.10) untouched —
  no lever accepted yet.
- **Loop iterations (operator self-approval, round 3):** two bounded L-stitch
  levers implemented, observed, and honestly rejected — iter-1
  `step_fast` python-values fast path **−0.57%** (182.19 → 181.16), iter-2
  device-handle + position-buffer hoisting **+0.50%** (→ 183.10); both inside
  the ~±1% run noise, both reverted (backups `*.bak-lever1/2`, canary OK).
  ## Loop iterations (operator self-approval, round 3):** two bounded L-stitch
  levers implemented, observed, and honestly rejected — iter-1
  `step_fast` python-values fast path **−0.57%** (182.19 → 181.16), iter-2
  device-handle + position-buffer hoisting **+0.50%** (→ 183.10); both inside
  the ~±1% run noise, both reverted (backups `*.bak-lever1/2`, canary OK).
  **The L-stitch micro-lever floor is double-evidenced**; remaining server
  sink (~60 ms/step op-dispatch) is structural pending WD/M15b. Ledger:
  `~/.dsh/profiles/desktop/autohelix/shim-profile-8b/ledger.jsonl` (2 records,
  full vertex provenance, both pass the hard gate).

**Comparison discipline (operator direction, round 3):** the baseline trace
is REQUIRED for every comparison — all observes route through
`autohelix_observe` with `baseline_path` (pin + integrity verified first, a
`reference` event traced per run, tool-parsed walls only). Iter-1/iter-2
predated this correction (script-parsed walls, no traced reference) — noted
as a deviation; the fresh tool-routed reference is **180.72 ms/tok**
(4th observation of the unchanged tree; spread 180.72–183.10, ±0.65% around
the ~181.8 mean — matches the noise-band estimate).
- **H5 split (round-2 pacing probe, `profile/m15_pacing_split.json`):**
  server step wall **108.0 ms/tok median** (p90 133, 508 steps, 5 request
  boundaries detected) = **59.3%** of the client-observed wall; client
  pacing/delivery ≤ **74.19 ms/tok** (upper bound). **Server-true shim cost
  ≈ 5.7× native** (108/18.88) — the 9.6× headline overstates the server gap
  by including the measurement frame. Remaining server-addressable sink =
  ~60 ms/step python/op-dispatch (H1) — facade-scale work, not a
  single-lever edit; the client-pacing share belongs to the probe/HTTP frame.
- Shim TP1 wall REPRODUCED: 182.19 vs M15 G-A rerun 182.54 (0.2%).

## Attribution (hcTracer api,stream; 507-step anchor; window wall 116.8 ms/tok traced-side)

| rank | sink | ms/tok | hypothesis | verdict |
|---|---|---|---|---|
| 1 | idle-gap (no API in flight) | 81.19 | H5 / L-sched | confirmed — **upper bound** (client streaming pacing conflated) |
| 2 | python/uncovered wall | 68.60 | H1 / L-stitch | confirmed |
| 3 | host_submit | 25.61 | — | symptom: 738k launches + **7.37M hcGetDevice** per 507 steps |
| 4 | sync waits | 6.44 | — | — |
| 5 | device kernels (gemv 5.50, elem 3.42, copies 3.12) | 12.6 | H2 refuted / H3 confirmed-minor | score-math fallback: no fused attention kernel exists — kernel-class refutation is expected |

**top_path: L-sched (confirmed)** → next candidate L-stitch. Both are the same
underlying mechanism: per-op python/context churn between engine and ic.
`hcGetDevice` density is present in the NATIVE BPprod trace too → vendor-layer
per-op context fetch; a fix requires the WD coherent rebuild, not a shim-side edit.

## H6 / S4 outcome: blocked-by-vendor-rebuild

Executed the full E2 rebuild chain: `_infinicore` rebuilt (pybind 2.13.6,
`mha_kvcache` bound, no op-name regressions) → same-toolchain `_infinilm`
rebuild compiled but **failed the cross-module enum smoke PRE-SWAP**
(`Device.Type` registration does not unify across the two pybind modules) —
the exact M15 R-D failure class. Script `set -e` aborted before swap;
deployed `_infinilm` untouched; `_infinicore` restored and md5-verified
(`5a50787a…`); native canary import OK. Kernel-bound hosting (and the
196.66-class re-measure) re-activates only on the vendor's coherent rebuild
(WD). The M15 kernel-bound datum (196.66 first run) stands.

## Harness contract change (hard, operator direction)

The profiling vertex is now a HARD gate in `autohelix-harness` (trace layer):
source-lever `accept`/`metrics_reject`/`constraint_failed` records without
`vertex` provenance are rejected; `lever` must equal `vertex.top_path`.
Spec doc, DETAIL, and both controller skills updated; unit-tested. Live for
new sessions; self-enforced in this session until plugin reload.

## Campaign state

- Baseline pinned (override traced): native TP4 18.883, goal ≤20.77, tol 8%.
- S1–S3 done; S4 blocked-as-recorded; S5 open (first real lever = facade
  op-ladder python overhead; vendor-C++ items gated on WD); S6 review page live.
- Open question flagged for the operator: how much of the H5 gap is
  client-pacing vs server idle → ANSWERED (round 2): 59.3% server step wall /
  ≤40.7% client pacing; see Headline. Next S5 code lever would be the facade
  op-dispatch path (~60 ms/step, H1) — project-scale, operator decision.
