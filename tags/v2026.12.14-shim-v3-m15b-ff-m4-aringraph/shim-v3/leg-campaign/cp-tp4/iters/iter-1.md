# Iteration 1 — L-capstream (ACCEPTED, −57.5%)

- **Baseline tree**: tag `v2026.12.10-shim-v3-m9-cpresume`,
  vendored_vllm/m9_tp4_captured.py md5 `5c4a66928d2cff0bb241710006310522`
  (byte-verified vs the tag copy).
- **Post-edit md5**: `3f9d15476a7b4c9398bfadf5f323de5a` (tree KEPT;
  pre-snapshot `iters/iter-1/m9_tp4_captured.py.pre`).
- **Lever**: give every rank its own capture stream —
  `self.cap_stream = torch.cuda.Stream(device=dev)` and
  `torch.cuda.graph(g, pool=pool, stream=self.cap_stream)` (was: no explicit
  stream → torch's class-level `default_capture_stream`, created for
  rank0/card4, so ranks 1–3 captured onto a foreign device).

## Evidence chain

1. **Mechanism (pre-lever attribution, `profile/m9tp4_attribution.json`)**:
   torch capture_end UserWarning "The CUDA Graph is empty … wrong device or
   stream" + random-input validation `gA bad=36 gB bad=36 gC bad=1` on ranks
   1–3 (73/73) in EVERY baseline run → whole-rank eager fallback;
   devtime micro-benchmark: captured graphs 9.2 ms/step device vs eager
   closures 76.7 ms/step; eager ranks' host 126 ms/step on-CPU vs 62 (rank0).
2. **Constraints (iter-1, all PASS)**:
   - C1 scope: only `vendored_vllm/m9_tp4_captured.py` changed.
   - C2 parity (independent workload: alt prompt, 64 greedy tokens): runner
     PASS, bitwise vs TP4-eager, votes match across ranks, 64 tokens, token
     stream IDENTICAL to the pre-lever reference, hf_div class unchanged (17).
   - C3 tooling: campaign scripts md5-identical to pre-iter.
3. **Gate observe (autohelix_observe, pinned baseline d6b14321…, tol 10%)**:
   cp_tp4_decode_ms_tok = **65.6867** vs before 154.6394 (**−57.5%**).
   graphs_live = `[[36,36,1]] × 4` (all ranks captured), bitwise PASS,
   votes match, sanity 32 tok / 31 steps × 4 ranks. Gate (≤ +10%) PASS;
   goal ≤ 33.79 NOT yet met → loop continues (downstream: trace).

## Interpretation

- Wall 154.6 → 65.7 ms/step with zero numerical change (same closures,
  now actually captured on their own devices; attention stays eager by
  design). Confirms F-TP4-3 (empty-capture root cause) and the
  host-dispatch-bound model of the baseline wall (eager ranks were pacing
  the collective chain, F-TP4-1).
- Residual 65.7 vs ~26 ms of device stream work per rank: re-attribution
  queued (D2_postcap) per R6 — candidate next levers: L-syncscope (device-wide
  sync semantics), L-gilhost (residual host floor / attention dispatch 46 ms).

## Disposition

- Ledger: iter 1 `accept` (autohelix_trace, metrics above, paths_changed).
- Tree KEPT at 3f9d1547…; revert = `tests/m9tp4_revert.sh iter-1 vendored_vllm/m9_tp4_captured.py`.
- Budget: 6 iterations; 1 spent. Ship = human decision.
