# Iteration 2 — L-capattn (SURPASS_STOP, goal met at 22.36 ms/tok)

- **Tree before**: iter-1 accepted state, `vendored_vllm/m9_tp4_captured.py`
  md5 `3f9d15476a7b4c9398bfadf5f323de5a` (L-capstream).
- **Post-edit md5**: `425aded77e6087fb03a168381390bd6b` (tree KEPT;
  pre-snapshot `iters/iter-2/m9_tp4_captured.py.pre` = iter-1 state).
- **Lever**: capture the eager attention segment as one CUDA graph per
  (layer, s) pair — `gat[(li, s)]`, graph body IS `_attn_eager` (arena
  append + exact-S attention + o_proj) captured verbatim, so kernels and
  buffer addresses are identical to the eager path. Built lazily at the top
  of `decode_step` (state-dead point: q_r/k_r/v_r/arena rows are re-produced
  before any read), serialized across rank threads by a class lock
  (F-M9-13), with save/restore of everything the random-input validation
  touches. Per-graph validation failure falls back to the eager body for that
  (layer, s) only (capture-corruption ladder preserved).

## Hypothesis provenance (R6 re-attribution after iter-1)

D2 postcap (`probes/D2_postcap.json`, M9TP4_TIMING=1, diagnostic only):
with all ranks captured, `attn_eager` host dispatch = **52.8–53.2 ms/step on
every rank** = 72% of the 78 ms instrumented wall (36 layers × ~19 kernel
dispatches under 4-thread GIL contention), versus only **16.7 ms/step** of
uncontended device stream time for the same segment (D1 devtime). Replays
3.9 ms, ar_sync 9.5–10.7, ar_call 5.0. → the step was host-dispatch-bound on
attention. (Note: the runner's `timing_ms_per_step` field is mislabeled —
values are seconds/step.)

Pre-check probe `probes/opcheck_iter2.json` (v2): the alternative
L-attnvec (strided-view bmm to skip repeat_interleave) is NOT tensor-bitwise
vs the canonical path → rejected before any gate was spent; L-capattn is
bitwise by construction instead.

## Evidence chain

1. **Pre-check** (12 tok, skip-hf): 2556 attention graphs live per rank,
   0 fallback; bitwise vs eager; step p50 ≈ 23.6–23.7 ms.
2. **Constraints (all PASS)**: C1 scope = only
   `vendored_vllm/m9_tp4_captured.py`; C2 parity on the independent 64-token
   workload: bitwise vs TP4-eager, votes match, stream IDENTICAL to the
   pre-lever reference, hf_div class unchanged (17); C3 tooling unchanged.
3. **Gate observe** (autohelix_observe, pinned baseline d6b14321…, tol 10%):
   cp_tp4_decode_ms_tok = **22.36** vs before 65.69 (**−65.9%**; vs baseline
   154.64 = **−85.5%**). goal ≤ 33.79 **MET** → `surpass_stop`.
   graphs_live `[[36,36,1]] × 4` + 2556 attention graphs × 4 ranks;
   bitwise PASS, votes match, 32 tok / 31 steps × 4; div_hf 5 (reference
   class 17 is the 64-token workload; different workload, both documented).

## Known cost (must be carried to any promotion review)

The lazy build lands in decode step 1: **one-time 24.68 s** warm-up
(2556 captures × 4 ranks, serialized by `_CAP_LOCK`; step mean 818 ms vs
steady-state min 21.55 ms). Invisible to the p50 metric, real for
time-to-first-token. Follow-ups (not spent, campaign stopped at goal):
pre-build at startup; build from the seed watermark (currently builds
s 0..70 where only s0.. is ever replayed — ~71 wasted captures/layer).

## Disposition

- Ledger: iter 2 `surpass_stop` (autohelix_trace). Loop STOPPED (R1/R7).
- Tree KEPT at 425aded7…; revert = `tests/m9tp4_revert.sh iter-2
  vendored_vllm/m9_tp4_captured.py`.
- Budget: 6 iterations; 2 spent. **Ship = human decision.**
