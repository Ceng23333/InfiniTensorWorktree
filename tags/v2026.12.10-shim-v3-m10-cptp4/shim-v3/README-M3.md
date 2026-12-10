# M3 evidence log — static-KV memory service, allocator decoupling (2026-12-07 night, tj-112)

Tree: `/private/zenghua/worktrees-xstream-20261207/shim-v3/` · base = M2 freeze ·
canonical pattern: E4/S1 (mem-mechanism campaign) — ic-owned page arena + eager ic
narrow-copy append at page[t]; ic-to-ic ordering per E2 (no sync points).

## What M3 delivers
- `memory.StaticKVCache` — per-layer ic-owned K/V arenas allocated ONCE (max_seq_len
  slots, never resized); `update(layer, k, v)` = eager ic narrow-copy append at the
  layer's own position t (multi-token prefill and single-token decode); attention reads
  exact-length views `[:, :, :t, :]`. HF-Cache-compatible surface (`update`/`seq_length`/
  `reset`), so the qwen3 template takes it wherever the dynamic cache goes.
- Per-region registration: 2 regions/layer in the memory-service registry with the owning
  Tensor as holder; arena `_prov` wired so strict-mode lifetime checks fire on derived
  views (G-M3-3).
- `memory.census(tag)` — the v0 alloc-census port: ic memory_stats delta + registry delta
  across a block; the proof instrument for allocation-free decode.
- qwen3 `generate(..., cache="static"|"dynamic")` — identical math, identical greedy.

## G-M3 gate verdicts — ALL GREEN (infiniops backend)
| Gate | Verdict | Evidence |
|---|---|---|
| G-M3-1 static-vs-dynamic parity + KV oracle | **PASS** | `artifacts/g_m3_static_parity.json` — greedy identical static/dynamic **and** identical to the HF reference (fp32 + bf16); arena contents == dynamic cache **bitwise** per layer, per tensor (K and V), both dtypes |
| G-M3-2 allocation-free decode + census | **PASS** | `artifacts/g_m3_alloc_free.json` — (a) arena construction: exactly 4 ic allocs / 32768 B / 0 frees; (b) KV append path (2 layers × 20 steps): **ic alloc_count 0, free_count 0** — the decoupling claim; (c) 20 decode steps: live_bytes delta 0 every step, constant scratch 25 allocs/step (ic working outs — M4 capture pre-allocates); (d) dynamic contrast recorded |
| G-M3-3 arena registry + strict lifetime | **PASS** | `artifacts/g_m3_arena_lifetime.json` — 2 regions/layer registered+lookup; strict use-after-release raises on arena views; reset+re-append bitwise overwrite; overflow raises; views exact-length |
| Regression (M1+M2) | **PASS** | scope 15 files 0 hits · selftest 13/13 · functional 20/20 · race 0/20 · lifetime PASS · **gate-b fp32 PASS (greedy MATCH) · gate-b bf16 PASS (greedy MATCH)** |

## Findings
- **F-M3-1 (design): cache length is PER-LAYER state** — a shared counter double-counts
  when update() is called once per layer per step (caught immediately by the parity gate's
  mask-shape error; per-layer `_lens` is the fix). The lockstep invariant (equal lengths)
  is enforced by construction, not assumed.
- **F-M3-2 (design): ic-owned arenas get `_prov` wired at construction** — the M1 strict
  registry only fired on foreign-handle tensors; arenas without provenance bypassed
  lifetime checks entirely.
- **F-M3-3 (evidence): the decode step's ic scratch is constant (25 allocs/step, live
  delta 0)** — the transient `out=` buffers of the ic ops. The KV path itself is fully
  allocation-free (b: 0/0). M4's graph capture removes the scratch by pre-allocation.
- Registry churn from transient foreign handles (dynamic contrast: 2200 registered/479
  live over 20 steps) is recorded as expected M3 behavior; auto-release on view death is
  an M3+ refinement, not a gate.

## Rollback
Base for M4 = this freeze (`snapshots/shim-v3-m3.manifest.md5`). M0/M1/M2 snapshots
preserved under `snapshots/`. Vendor hardlink fork untouched (`.objs` rule).

## Pre-M4 eager smoke (2026-12-07 night, added after M3 freeze)
- **smoke@0.9B scaled-config** (`artifacts/smoke_eager.json`): PASS — deterministic,
  finite, ic live delta 0 across a full generate. **Caught a real leak**: per-call static
  arenas were never released (each generate pinned 2L arenas forever); fixed with a
  guaranteed `release()` in the generate finally.
- **smoke@REAL Qwen3-32B** (`artifacts/smoke_real32.json`): **PASS** — real weights
  stream-loaded strictly (619 tensors, 37 s), real tokenizer in/out: `"The capital of
  Germany is"` -> `"柏林…"` (Berlin — correct continuation); deterministic across two
  generates; finite; ic live delta 0; GPU peak 55.6/64 GiB. Run at 56/64 layers — the
  full 64-layer build hits the vendor allocator's silent-failure signature (HCBLASLT
  `A=(nil)` -> CopyKernel ATU/Xnack fault, no OOM raise) on a single card; multi-card
  full-model eager is integration scope (M5+), not a facade gap.
- Readiness verdict: **the stack is eager-ready** at real scale; the pre-M4 milestone
  boundary holds. Perf datum (informational only, eager bf16, single card, 56L):
  ~1147 ms/position incl. prefill amortized — D' perf work starts at M4/M5.
