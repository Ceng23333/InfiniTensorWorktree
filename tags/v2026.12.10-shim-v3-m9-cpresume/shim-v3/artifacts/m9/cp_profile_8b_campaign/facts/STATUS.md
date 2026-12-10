# STATUS — cp-profile-8b (CP-leg AutoHelix soft-harness campaign) — FINAL

Updated: 2026-12-09 18:55 (+08:00) — **campaign closed at iter 2/8 (plateau)**

## Outcome

**41.5519 → 38.6842 ms/tok decode p50 (−6.9%)** · 2 accepted source levers ·
0 parity breaks (gm82 bitwise vs native HF at every iteration) · goal ≤28.98
NOT met — vendor floors quantified (F-M9-22 per-segment replay sync tax 17.5
ms/step; GEMV kernel floor 10.9 ms/step; graph dispatch 5.7). Remaining
python-reachable levers < 2 ms/tok. Ship = human decision; result note at
host `notes/CP-PROFILE-RESULT.md`; review page `facts/review/index.html`.

## Contract (revised per operator decisions)

- Observe: `ssh tj-112 bash /tmp/m9cp_observe_run.sh` → `tests/m9cp_evalscope_observe.sh`
  = takeover pkill → CP captured-paged server (capture-once, port 8807) → evalscope
  gsm8k200 LIMIT=10 × 128 tok greedy (sequential) → parse latency JSON →
  `##autohelix[cp_decode_ms_tok=<p50>]`. Sanity gates: 10 reqs / 0 errors / 1280 tok.
- Baseline: pinned `cp_decode_ms_tok=41.5519` (tolerance 5%) — fiducial band
  (41.84 frozen leg; 41.4–44.3 steady band). Integrity `1961b9e3…`, goal
  `cp_decode_ms_tok ≤ 34.0 (lower)` pinned with operator approval. Override history
  in `baseline-trace.jsonl` (CPB engaged-parallel arm dropped; evalscope CP-leg
  restored).
- Gate: `max_regression_pct 2` vs pre-lever observe. Constraints: gm82 8B stream
  parity (grep target corrected to `artifacts/m9/m9cap_gm82_8b.json`) + tree sanity.
- Budget: 8 iterations. Ledger: `soft_harness/ledger.jsonl` (via autohelix_trace)
  + `soft_harness/iter-N.md`. Rank file: host `profile/autohelix_request.json`
  (attribution merged from `profile/m9cp_attribution.json` when present).

## State

- [x] Skills loaded (campaign-operator, protocol-reference, source-engineer)
- [x] Host takeover discipline verified (P=8 P-parallel campaign drained 16:39:53,
      `P_PARALLEL_LEGS_DONE`; clean pgrep before every GPU run)
- [x] Observe tooling: evalscope CP-leg driver `tests/m9cp_evalscope_observe.sh`
      (validated; in-process `tests/m9cp_observe.py` kept as diagnostic)
- [x] Baseline pinned 41.5519 tol5% · goal ≤28.98 (min(VL 28.98, BP 29.07)) —
      integrity `4bb60e17…`
- [x] V-trace vertex (hcTracer -t api,stream + robust stream attribution):
      window ≈292 complete steps; sync_wait 18.4, host submit 8.8, GEMV floor
      11.4, gather 1.44, elementwise 5.2, graph dispatch 5.9 (all ms/step,
      tracer-inflated, ranking-only). top_path L-roll (mechanism-matched)
- [x] **iter 1 — L-roll — ACCEPT: 43.3267 → 38.6788 (−10.7%)**, gm82 bitwise
      PASS with lever loaded; ledger `soft_harness/ledger.jsonl`, doc iter-1.md
- [x] V-trace re-run (post-L-roll): gather 1.44→0.02 ms/step ✓ mechanism verified
- [x] **iter 2 — L-appbatch — ACCEPT (noise tie 38.6788 → 38.6842)**, gm82 bitwise
      PASS; hypothesis falsified honestly, ledger iter-2.md
- [x] L-sync decomposition (syncprobe 1/2/3 + complete-trace clustering):
      sync tax is per-segment-replay runtime behavior (F-M9-22) — not python-reachable
- [x] Loop STOP at 2/8 (plateau; remaining reachable < 2 ms/tok vs 9.7 gap)
- [x] Closeout: `notes/CP-PROFILE-RESULT.md` on host; facts review page
      `facts/review/index.html`; ledger + STATUS final

## Decisions log (operator, 2026-12-09)

1. P=8 P-parallel campaign drained before launch (user-directed wait; verified).
2. Observe tool = evalscope (user: "why not use evalscope as campaign tool").
3. CPB engaged-parallel baseline semantics: tried, then dropped ("ignore CPB
   campaign indeed, only evalscope for campaign"); baseline re-pinned to the
   evalscope CP-leg P=1 measurement.
4. Goal threshold 34.0 approved after re-measurement ("Pin 34.0 (Recommended)").
5. BP/VL reference legs via production entries (inference_server.py / vllm serve)
   is a leg-campaign follow-up; the CP campaign notes will mark the frozen
   VL/BP rows as shell-shaped (effective_parallel=1) records.
