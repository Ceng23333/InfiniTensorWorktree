# LOCK v2026.12.14-shim-v3-m15b-clean-freeze-bs1 (2026-12-14)

shim-v3 frozen under the SAME tiered-tracking convention as the parent.
Parent: v2026.12.14-shim-v3-m15b-clean-freeze (commit 54c9ea4 on
adapt/qwen3-235b-mars, UNCHANGED — this freeze rides it as the next commit;
no tag rewrite).

## What this freeze adds (the batched pick)

- `tests/gg_batch_proto.py` — BS-M1 batched generic decode graphs (B=2):
  `[B,…]` device statics, per-row `total_kv` masks (additive −inf before
  softmax), per-sequence contiguous pool partitions (row 0 owns slots
  [0,2048), row 1 [2048,4096)), 36 one-graph-per-layer segments, ARs
  in-graph on the dedicated `_AR_GPG` — picked from the shim-v3-batched
  fork (Batched shim campaign).
- Recorded gate evidence: `artifacts/gg/bsm1_20261214/
  bs_gate_fork_20261214.out` (fork run 13:20–13:30) and
  `bs_gate_main_20261214.out` (main-tree re-run 14:1x–14:2x) — the two runs
  are BYTE-IDENTICAL in every recorded field (deterministic replay).
- `profile/PLAN-batched-serving-shimming-20261214.md` carries the BS-M1
  RESULT section + the BS-M0..M4 plan.

## Verdict (BS-M1 gate, run twice)

All 4 ranks × 2 runs: `bs_capture graphs=36`; per-row parity vs ctx-fed
piecewise-eager — **row 0 (p=130) tok_match=true maxdiff 0.171875**;
**row 1 (p=383) tok_match=true maxdiff 12.439453125** (the recorded near-tie
class: row 1's divergence forks late in the generation); **`bs_gate
all_tok_match=true`**; exitcode=0. GG-M1 regression gates green in the same
runs (g1, g2-span bitwise, g2_span_r2 determinism, g2 48/48). The
`gen_gate all_tok_match=false` line is GG-M1's own recorded near-tie gate
result on the same run — not a batched-path regression (the batched rows
are gated by bs_gate, which is true).

## Scope / caveats

- BS_B=2 only; the B=4 sweep, serving integration
  (`--max-batch-size > 1`, `INFINITORCH_M15_TP_BATCH`), and the throughput
  ladder are BS-M2/M3 — see the plan doc. B=1 remains the default serving
  configuration; this freeze adds the proto + evidence only.
- The eval/quality A/B (identical correctness pattern, index-8 near-tie
  divergence) is recorded in the PARENT freeze (GG-M3-EVAL-AB-RESULT) and
  is unchanged by this pick.

## Assembly

- Tracked set: <TAG>.tracked.tar.gz + <TAG>.manifest.git.md5 (verified).
- Evidence tarball: <TAG>.tar.gz + <TAG>.manifest.md5 + <TAG>.sha256 —
  cptp4-tagstage/<TAG>/<TAG>/ on tj-112 Lustre.
- Publish: plumbing commit child of 54c9ea4 on adapt/qwen3-235b-mars +
  annotated tag (no tag rewrite anywhere).

## ADDENDUM 4 (2026-12-14 16:0x +08) — operator prune: tests/, profile/, *M*.md

Per operator directive, this tag's tree prunes `tests/` (incl. the BS-M1
proto and all drivers), `profile/`, and every `*M*.md` document. The verdict
layer stands: results/ledger.jsonl (13 lines, BS-M1 gate row included) and
this LOCK. Recovery: everything pruned is in the EVIDENCE tarball
(sha256 3d173794… on tj-112 Lustre) and in the parent tags
(v2026.12.14-shim-v3-m15b-clean-freeze → 54c9ea4 carries the full 424-file
set; the BS-M1 gate transcripts are also in the Batched-shim campaign
records). B=1 serving default unchanged.
