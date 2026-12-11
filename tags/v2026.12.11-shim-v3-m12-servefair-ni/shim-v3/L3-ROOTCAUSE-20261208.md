# L3 ROOT CAUSE — batched-rope v2 corruption (2026-12-08, bisected & closed)

Evidence: `artifacts/postfix/l3_chase.json` (v1) + `l3b_chase.json` (refined),
logs `logs/postfix/l3_chase*.log`, probe scripts `tests/`-copied from
`scripts/remote/tj112/probe_l3{,b}_chase.py`. Standalone probes — tree never
patched during the chase.

## Result matrix (0.6B/28L, one step from identical prefill+capture)

| variant | order | rope math source | token | final h_norm | verdict |
|---|---|---|---|---|---|
| ref (real step ×2) | original | q2v views | 13, 576 | 434.58 | anchor ✓ |
| orig (v1) | original | q2v views | 13 | 434.58 | replica faithful ✓ |
| staging_math_only | original | staging copies | **13** | **434.58** | **PASS** ✓ |
| orderAB_only | all-proj loop, then all-attn loop | q2v views | 61898 | 6591 | CORRUPT |
| v2_full | all-proj → batch rope → upfront scatter | staging batch | 61898 | 6591 | CORRUPT |
| v2_sync | v2_full + ic sync after scatter | staging batch | 61898 | 6591 | CORRUPT (sync irrelevant) |

Layer-0 attn_out norm is **bit-identical (6.379374980926514) in every variant**;
divergence starts exactly at L1.

## Root cause

**Program-order data-dependency violation, not vendor behavior.** The v2
reorder hoisted all `proj_{li}` replays into a first loop — but `proj` reads
`h` (through `ln[li]`), and `h` is only correct after `mlp_{li-1}` replays.
Stream order = program order, so from L1 on every proj consumed a stale
post-embedding h; the gather then copied garbage into staging; rope wrote
garbage; attention propagated it. Everything downstream (upfront scatter,
batched math) was innocent — proven by `staging_math_only` passing with
staging-source math in the original order, and by L0 being bit-exact
everywhere (proj_0's input, the embedding, was correct in all orders).

Refuted hypotheses from M7-stretch: capture-warmup pollution ❌, torch→ic
cross-stream visibility ❌ (sync changed nothing; correct-order staging is
bit-exact).

## The execution-order contract for L4 (token-level capture)

1. `proj_{li}` must be launched AFTER `mlp_{li-1}` in stream order — or be
   captured INTO THE SAME GRAPH as `mlp_{li-1}` (fuse across the layer
   boundary: segment = [mlp_{li-1}, ln_li, proj_li]).
2. The per-layer eager rope write (`q_rope[li]`/`k_rope[li]`) must happen
   after `proj_{li}` and before `append/attn_{li}` — it can read from torch
   staging copies (safe, proven), but its VALUES can only be correct after
   proj_li, so **all-layers-upfront rope scatter is impossible** in eager.
   To remove it from the eager path, rope must move INTO the captured proj
   segment (ic ops over registered buffers — the B5-rule direction), not be
   re-ordered around it.
3. Staging copies ic→torch mid-interleave are bit-safe (no sync needed).

## What this unblocks (L4 design)

- SAFE: fuse `rope-norm-rotate` into the proj graph (contract 2); fuse
  `mlp_{li-1} + ln + proj_{li}` into one transition graph (contract 1); keep
  append+attn per-layer eager (attn stays the torch segment) or capture the
  append pre-write.
- FORBIDDEN: any reordering that separates proj_li from mlp_{li-1}; any
  all-layers-upfront rope write.
- Expected remaining budget after L4 (0.6B): launches 11.28 + sync 8.15 +
  getDevice 0.54 ≈ 20 ms/tok host → target host ≈1–2 ms/tok → wall ~12–15
  ms/tok (< InfiniLM 24.2), per PLAN-levers L4.
