
---

# M4-continued RESULT — parity RESTORED, gated (2026-12-08, tj-112)

Supersedes the "hard blocker (vendor coexistence)" diagnosis drafted overnight:
that attribution was **wrong**. The parity break was three shim/test defects
plus one measurement bug, found by instrumented stage-chasing (probes
`tests/g_m4_probe{A..P}*`, evidence `logs/g_m4_probe*.log`,
`logs/g_m4_replay_repro8.log`); full analysis in
`FIXES-GM43-20261208.md`. No vendor change is required for parity.

## Defects fixed (all in-tree, backups `*.bak-*`)
1. **Rope/append order** (`qwen3.py::step`): `cache.update` appended
   `k_rope[li]` BEFORE the attn segment wrote the current token's rotated k —
   the arena's current position held the previous token's k (warmup garbage at
   step 1). Fix: eager rope for the current token before the append; the
   captured attn segment keeps only scores/softmax/AV.
2. **Wrong-axis + double q_norm/k_norm** (`seg_proj`): normalized the whole
   `(1, n·HD)` row; eager path normalizes per-head over HD, once. Fix: removed;
   single per-head application in the eager rope step.
3. **Missing ic-stream sync in `step()`** — `torch.cuda.synchronize` does not
   cover ic-side work; callers read stale logits. Fix: `sync_stream()` before
   returning logits.
4. **Test bugs** (`g_m4_replay_decode.py`): 2-D logits `[:, -1].argmax()` read
   the last VOCAB entry (= "token 0" everywhere); parity comparison off-by-one
   vs the prefill argmax. Both fixed (`*.bak-tokenfix` holds the original).

## G-M4-3 after fixes (infiniops backend, real Qwen3-32B)

| Run | Verdict | Numbers |
|---|---|---|
| 8L / 4 new tokens | **PASS** | full greedy parity; 17.9 vs 84.2 ms/tok (**4.71×**); alloc-free |
| 56L / 16 new tokens | **PASS with one recorded bf16 near-tie** | steps 1–14 **bitwise == eager**; step 15 flips with top-2 gap **0.125 logits** (F-M5a noise class; probe P margins); 112.8 vs 314.9 ms/tok (**2.79×**, D′ target ≤222 ✓); alloc-free; the overnight NaN signature is gone |
| selftest after fixes | PASS | 13/13 |

## Regression re-run on the fixed tree (artifacts/postfix/, logs/postfix/)
selftest 13/13 · G-M1-1 functional PASS · G-M1-2 race PASS · G-M1-4 lifetime
PASS · G-M1-3 scope **PASS after documented spec amendment**
(`tests/g_m1_scope.py`: `_cap_retain` ban stale — M4-core's sanctioned
auto-retain reuses the name; last pre-amendment run predated the M4-core tree
change) · G-M1 capture-probe PASS · **gate-B fp32 PASS · gate-B bf16 PASS** ·
M4 capture-oracle + lifecycle · M3 arena/alloc-free/static-parity (see
`logs/postfix_suite_summary.log` for the full table).

## Correction to the ledger
- The overnight §5 claim "hcPytorch graph pools corrupt ic hc_memory
  allocations … torch segments emit NaN" does not describe the parity break:
  the wrong tokens reproduce with **zero graphs** (all-eager control, probe C).
  The 56L NaN was arena-content garbage flowing through masked softmax; the
  exit `hc_memory bad ptr` / double-free (F-3) remains a real, separate,
  open vendor issue.
- Perf discrepancy resolved by measurement: reproducible replay is
  **112.8 ms/tok (2.79×)**; the overnight "65 ms/tok (4.9×)" has no surviving
  artifact.
- New test-infrastructure note: the module-path GEMM shows call-order-dependent
  results in some sequences (probes G/I) — unresolved, tracked separately; the
  raw ic/ic GEMM chain is stable and is what the decoder uses.
