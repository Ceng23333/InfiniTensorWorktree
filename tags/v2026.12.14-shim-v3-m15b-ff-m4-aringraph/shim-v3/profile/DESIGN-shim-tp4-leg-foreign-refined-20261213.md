# DESIGN — shim TP4 leg, refined on the foreign mechanism (v2)
# 2026-12-13 08:4x +08 · supersedes the "five structural blockers" framing ·
# parent: MILESTONES-shim-tp4-8b-rearm-20261213.md (FF track) · campaign shim-tp4-8b

## 0. THE ANTI-FORGETTING RULE (process fix, operator-raised 2026-12-13)

**Profiling and design rounds MUST reconcile against §1 (HISTORY MANIFEST)
before proposing any lever or "blocker".** Every sink identified in a profile
must be mapped to a historical mechanism or explicitly declared novel. The
manifest travels with the campaign artifacts (`autohelix_request.json` carries
it; driver refreshes preserve it). Failure to reconcile = the round is void.
This rule exists because the 2026-12-13 design round re-derived blockers that
M0–M4 had already solved — caught by operator review.

## 1. HISTORY MANIFEST — sink/need → foreign mechanism → proof (LOAD-BEARING)

| # | sink / need (P3-vertex or lesson evidence) | foreign mechanism (THE fix) | proof milestone |
|---|---|---|---|
| 1 | hcblas streams invisible to torch ordering; per-op sync debate (F-M8-P1-8) | `foreign_stream_attach()` — the ONLY stream mechanism; ordering carried by the M0 stream contract (fork serializes same-stream torch/ic, F-2) | M0, M2 |
| 2 | zero-copy buffers across ic ↔ torch (pool views, E2 binder, ctx buffers) | `ForeignTensor` POD: `C.from_blob`/`strided_from_blob` in, DLPack capsule out — zero-copy BOTH directions | M1 |
| 3 | allocations inside/around capture (graph pools, workspaces) | arena allocator service (M3 extension of the foreign-tensor service) | M3 |
| 4 | segment registry / lifecycle / stitch | `infinitorch.services.graph.GraphCoordinator` | M4 |
| 5 | collectives around segments | eager-between-replays; nccl PG (iter-2) or ccl comm (threads mode) | M9 captured |
| 6 | ic handles need fixed addresses under capture | retained foreign handles wrapped ONCE before any recording | m9_captured_paged |
| 7 | per-step metadata (table/slots/seqlens) as python dict | retained device buffers written per step (ForeignTensor), replacing python reads in the frozen model path | M1 + m9 `seed_cache` |
| 8 | history gather grows with t_tot (shape dynamics) | span buckets + lazy rebuild + `lazy_positions` accounting (0 lazy in measured traffic) | m9_tp4_captured (GAT_SPAN=65) |
| 9 | ic GEMM over foreign buffers | torch-only whole-layer segments; ic GEMM → torch matmul on the SAME wT (iter-4b rule) | F-M8-P1-4-does-not-reproduce (M9-1 matrix) + m9_captured_paged |
| 10 | segment mis-capture corrupts | capture-corruption ladder fallback granularity | M9CAP4_GRAN |
| 11 | weight-shard integrity | M12 reconstruction checksum (hash vs checkpoint slice) | M12 |
| 12 | shared-runtime coupling order (E0) | ic warm = `context.set_device` BEFORE any shim torch work; engine process keeps ic out (M4-S1 keep-out) | M4-S1/E0 + M15 fix |

**Reconciliation example (how to use this table)**: the 2026-12-13 round
identified "hcblas streams invisible to torch capture" as blocker #4 — row 1
voids it (`foreign_stream_attach`). "ic ops on foreign buffers unreliable" as
blocker #5 — row 9 voids it (torch-only segments). Both were solved history.

## 2. REFINED ARCHITECTURE (per-rank worker, TP4 processes spine)

Components (all in the editable shim tree; zero model-file edits; frozen
captured modules untouched):

```
worker (1/card, persistent)
├─ init: foreign_stream_attach()            [M2 — row 1]
├─ init: retained handles: pool K/V, ctx buffers, wT weights   [M1 — rows 2,6,7]
├─ init: ic warm context.set_device (E0 order)                 [row 12]
├─ init: shard loader + M12 hash ack                           [row 11]
├─ GraphCoordinator: pre_{li}/post_{li} segments (36×2)        [M4 — row 4]
├─ nccl PG (ARs eager between segments)                        [row 5]
└─ loop: recv step → write ctx buffers → replay pre/post ×36
        → sync (stream contract) → argmax → send vote
```

### 2.1 Segment map (per ruleset layer li; torch-only whole-layer graphs, law 9)

| segment | contents (all torch ops on wT/fixed buffers) | eager glue around it |
|---|---|---|
| `pre_{li}` | input_layernorm(fused) → q/k/v mm → qk_norm(fused) → rope(cached cos/sin) → scores(cached mask, gather via ctx buffer indices) → **pool append** (scatter via ctx slot indices) | — |
| AR_{li} (eager) | nccl all_reduce(o_partial) | between pre/post |
| `post_{li}` | o_proj mm → AR-accum add → +residual → post_ln(fused) → gate/up mm → silu·mul → down mm → AR-accum add → +residual | between layers |
| `final` | norm(fused) → logits mm | before argmax |

Dynamic values (slot indices, table) are READ FROM retained device buffers —
capturable as data-dependent values with span-static shapes (law: span buckets,
row 8). The feed's python dict becomes a buffer write (row 7) — the E1 semantic
(slots/table/t0) is preserved bit-for-bit; only its storage moves.

### 2.2 Stream / memory plan

- ONE foreign-attached stream per worker (row 1); no device-wide syncs in the
  steady state — the step-end sync remains as the vote read barrier (L-syncbarrier).
- Retained fixed-address handles wrapped ONCE at init, before any recording (row 6).
- Graph/arena memory via the M3 service (row 3); per-rank budget sized in FF-M0
  review (pool already fixed-address; graphs add activation pools per span).

### 2.3 What is explicitly OUT of scope

Model-file edits (B-discipline) · frozen captured modules (`m9_tp4_captured.py`,
md5-checked) · engine internals (capture stays in the shim tree) · runtime
`.so` builds (WD track).

## 3. EXPECTED WALL BUDGET (post-refinement, honest)

| component | today (163.81) | refined target |
|---|---|---|
| host dispatch | ~120–140 ms | ~15–25 ms (36×2 replays + AR eager glue + buffer writes) |
| AR lockstep tax | ~25.5 ms | shrinks with drift (less host jitter between ranks) — target ~10–15 ms |
| GPU kernels | ~44 ms (incl AR) | unchanged |
| pipe/coordination | ~2–5 ms | unchanged |
| **client wall estimate** | **163.81** | **~90–120 ms/tok** (verify, never assume — R-E band decides) |

## 4. GATES → FF-M0..M4 (milestone doc §FF)

FF-M0 = review/adopt THIS design (the segment map above is the deliverable;
½ session) · FF-M1 = single-layer capture prototype, bitwise/near-tie parity +
replay-faster gate · FF-M2 = 4-rank integration (0 lazy builds in traffic) ·
FF-M3 = CAPTURE=1 campaign arm, R-E verdict vs the 163.81 band · FF-M4 records.

## 5. REFERENCES (the history this design stands on)

M0 stream contract (F-2) · M1 ForeignTensor · M2 foreign_stream · M3 arena ·
M4 GraphCoordinator · M8 zero-copy pool views (probe-A, bitwise) + F-M8-P1-3/4/6/8
lessons · M9 captured segments + corruption ladder + ic-linear matrix · M12
loader checksum · M14 discipline (foreign_stream_attach + retained handles +
torch-only segments) · M15 E1/E2 contracts + P3 profiler vertex.
