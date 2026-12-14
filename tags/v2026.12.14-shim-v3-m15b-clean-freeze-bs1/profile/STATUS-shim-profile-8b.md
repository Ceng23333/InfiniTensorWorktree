# STATUS — campaign shim-profile-8b (AutoHelix soft-harness, tj-112)

Updated: 2026-12-12 22:5x +08 · Controller: DSH soft-harness (autohelix-* tools) ·
Plan: `PLAN-M15-SHIM-PROFILING-AUTOHELIX-20261212.md` (local workspace)

## Baseline (pinned, human-OVERRIDE per operator direction)

- **Baseline family = NATIVE InfiniLM paged TP4 production path** (operator
  2026-12-12): `native_paged_tp4_decode_ms_tok = 18.883` (fresh observe via
  `tests/native_tp4_observe.sh`, exact M15 G-R R2′ recipe: TP4, paged,
  graphs-on + tune4, restored runtime; 10/10, 0 err, 1280 tok — in the R2′
  band 19.25 ± band ≤31.89).
- Integrity `388fe607…` (override of the first S2 self-baseline
  shim-TP1 182.1914 / `f401cef5…`, both traced on the sibling -trace.jsonl).
- **Goal/stop rule:** shim leg reaches native ×1.10 →
  `shim_decode_ms_tok ≤ 20.77`. Accept gates still compare pre-lever
  observe walls (spec discipline); the shim S2 snapshot (182.1914) stays
  the pre-lever reference for iteration deltas.

## Stage log

| stage | status | result |
|---|---|---|
| S0 TP4 recon | DONE | seam is TP1-only (model_runner shim branch skips DistConfig; shim_engine.py has no rank/CCL). Verdict doc `profile/m15_tp4_recon.md`; TP4 = `L-tp4` backlog (M15b project) |
| S1 observe driver | DONE | `tests/m15_seam_observe.sh`; smoke PASS `shim_decode_ms_tok=182.1914` (10/10/0err/1280tok, 0.2% off M15 G-A rerun 182.54) |
| S2 baseline | DONE (override) | native TP4 18.883 pinned; goal ≤20.77; tolerance 8% |
| S3 attribution vertex | DONE | `profile/m15_attribution.json` (507-step anchor, hcTracer api,stream; truncated at size cap) + `profile/autohelix_request.json` merged |
| S4 E2 A/B diag | PENDING | needs exposure `.so` re-apply + restore (R-G discipline) |
| S5 lever iterations | CLOSED — floor arm | pacing probe split H5 (server step wall 108.0 ms/tok = 59.3% of client wall; client pacing ≤74.19). Both code-lever paths are gated: hcGetDevice/device-fetch = vendor C++ (WD); remaining server sink = ~60 ms/step facade op-dispatch (project-scale). Plan stop-rule arm "attribution shows the floor" fired; no fake iterations traced — ledger stays clean for a real lever post-WD |
| S6 facts + review | DONE | FINDINGS + STATUS + request doc synced (10 artifacts staged, hash-recorded); review page live |

## Attribution (instrumented, 507-step anchor; window wall 116.8 ms/tok traced-side vs 182.19 unprofiled client wall)

| phase | ms/tok | verdict |
|---|---|---|
| H5 gap (no API in flight) | 81.19 | confirmed — UPPER BOUND (conflates client streaming pacing + server idle) |
| H1 python/uncovered wall | 68.60 | confirmed |
| host_submit (hcLaunchKernel 738k, **hcGetDevice 7.37M**) | 25.61 | symptom: per-op facade churn |
| sync waits | 6.44 | — |
| device kernels total (gemv 5.50, elementwise 3.42, copies 3.12) | ~12.6 | H2 kernel-class REFUTED (score-math fallback — expected); H3 confirmed but minor |
| H4 cross-rank | — | blocked-tp4 (S0) |
| H6 kernel-bound vs fallback | — | needs S4 A/B |

**top_path: L-sched (confirmed)** → next candidate **L-stitch**. Both target the same
underlying mechanism: per-op python/facade churn between the engine and ic.

## Harness hard-constraint change (2026-12-12, operator direction)

The profiling vertex is now a **hard gate**: `autohelix-harness` `lib/ledger.js`
rejects any source-lever `accept`/`metrics_reject`/`constraint_failed` record
without `vertex` provenance (`top_path`, `top_path_status ≠
insufficient_evidence`, `attribution_source`) and requires
`lever == vertex.top_path`. Spec + operator/protocol skills updated; the gate
is live for new sessions (this session's loaded bundle predates the edit —
self-enforced here until reload).

## Campaign state

- Baseline pinned (override traced): native TP4 18.883, goal ≤20.77, tol 8%.
- S1–S3 done; S4 blocked-as-recorded; S5 closed on the plan's floor arm
  (attribution-complete; next code lever gated on WD/M15b — documented in
  FINDINGS); S6 done (facts + review page + FINDINGS/STATUS).
- The first REAL ledger iteration now needs only: the WD vendor rebuild
  (re-activates kernel-bound + device-fetch levers) or an operator-approved
  facade-fusion project (H1, ~60 ms/step) — then observe → trace (vertex
  provenance required by the hard gate) resumes exactly where this
  campaign stopped.
