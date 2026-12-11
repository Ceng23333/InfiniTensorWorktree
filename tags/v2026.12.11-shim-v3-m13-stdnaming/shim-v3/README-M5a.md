# M5a evidence log — eager baseline + real-scale integration (2026-12-07 night, tj-112)

Rescoped M5 executed BEFORE M4 (user-approved reorder): the D′ denominator (eager-shim
performance) is M5 work M4 needs anyway, and the eager profile is the coordinator's best
design input. Basis decision recorded: **option (a) — D′ re-based to facade-captured vs
facade-eager, single card, self-consistent** (the frozen 82±2 band was InfiniLM-native TP4;
comparing it to the single-card facade would be apples-to-oranges).

## Deliverables (real Qwen3-32B weights, 56/64 layers, bf16, single card)
- `tests/bench_facade_eager.py` — bands on the frozen-runner prompts (qs/long), static
  arena, per-step timing; long-context chunked-prefill oracle. → `artifacts/m5a_bands.json`
- `tests/parity_real56.py` — golden parity vs native-HF on the same GPU (sequential
  single-card). → `artifacts/m5a_parity.json`
- `tests/profile_eager_decode.py` — per-stage decode profile. → `artifacts/m5a_profile.json`

## G-M5a verdicts — ALL GREEN
| Gate | Verdict | Numbers |
|---|---|---|
| G-M5a-1 eager baseline bands | **PASS** | qs (5-tok prompt): prefill 422-435 ms/tok, **decode 1461 ms/tok** (p50 1459); long (298-tok prompt): prefill 5.1 ms/tok, decode 1462 ms/tok; deterministic across runs; torch allocated stable at 53.82 GiB post-run |
| G-M5a-2 golden parity (real 32B) | **PASS** | argmax-eq **1.0000**, mean per-position KL **1.588e-3** ≤ 2.5e-3 (Gate-C′ lineage bound), finite; greedy diverges at token 1 via the static-cache path (top-2 within bf16 GEMM noise across two math libraries) — recorded, C′-precedent allowed |
| G-M5a-3 long-context chunked-prefill oracle | **PASS** | 256+256 vs single 512 prefill: last-logits argmax-eq, KL 6.7e-3, 8-token greedy parity; **bitwise unattainable by design** across different GEMM shapes (criterion corrected — the M3 bitwise gate compared same-shaped runs and stays valid) |
| G-M5a-4 profile | **DONE** | per-stage table (below); the M4 design input |
| Regression | **PASS** | selftest 13/13 · gate-B fp32 PASS · M1 lifetime PASS · M3 arena PASS · M3 alloc-free PASS |

## The profile (M4 design input — mean ms/step over 8, sync-per-stage ratios)
| group | ms/step | share |
|---|---|---|
| **ic GEMMs** (down 623 · gate_up 491 · o 149 · qkv 141 · lm_head 76 · embed 0.4) | **1479.7** | **~85%** |
| bridge-torch (attn 96 · rope 29 · residual 23 · silu 14) | 163.2 | ~9% |
| ic norms (ln 40 · qk_norm 38 · final 0.4) | 78.4 | ~5% |
| KV append (M3 arena) | 9.0 | ~0.5% |
| other (transpose/argmax/rotary) | 4.0 | ~0.2% |

**Reading for M4**: capture recovers the ~15% non-GEMM overhead; the dominant lever is
**decode-shape (M=1) GEMM efficiency on infiniops** (down_proj alone 623 ms = 25600×5120
at M=1). The coordinator should also treat the bridge-torch attention block (96 ms) as a
capture target. D′ math now has both terms: eager ≈ 1461 ms/tok; replay must land
≤ 1461/1.5 ≈ 974 ms/tok.

## Findings
- **F-M5a-1 (critical, lifetime): the strong-holder registry leaked every transient.**
  "Holder alive while registered" pinned each `from_torch` activation for process life
  (+1.46 GiB per short prompt, +5 GiB at 298-tok prefill → OOM at 32B scale). Fixed: the
  registry is now a **weakref tracking ledger** — the holder lives exactly as long as any
  shim view does (finalizer removes the record, `gc_released` stat added). The M3 arenas
  are unaffected (the cache holds its regions + provenance strongly; explicit release
  unchanged — M3 gates re-PASS).
- **F-M5a-2 (oracle design): bitwise cross-batch-shape equality is unattainable** —
  chunked vs single prefill GEMMs differ in shape, so bf16 rounding differs; oracle
  criteria corrected to argmax-eq + KL + greedy parity (M3's same-shape bitwise gate
  unchanged).
- **F-M5a-3 (memory, single card): full 64L eager hits the vendor silent-alloc failure**
  (HCBLASLT `A=(nil)` → ATU fault, no OOM raise); 56L runs clean at 55.6-60.7 GiB peak.
  Full-model eager needs multi-card or a leaner build — integration decision memo recorded.
- **F-M5a-4 (transformers 5.x)**: config objects rename rope attrs — read `config.json`
  directly for the facade config.

## Rollback / state
Evidence + harnesses frozen; M0-M3 snapshots preserved. Pod idle after runs; nothing left
running. Next milestone: **M4 — graph coordinator**, with a measured target
(replay ≤ 974 ms/tok) and a quantified stitch surface (bridge-torch attention block).

## POST-FREEZE CORRECTION (2026-12-07 ~22:55) — F-M5a-5, the 4.4x recovery

The user flagged the 1461 ms/tok eager baseline against the frozen 68.7 ms/tok native
TP4 band. Diagnosis (probes in logs/): **the B1-fork workaround re-materialized every
STATIC weight through the slow ic contiguous path on EVERY linear call** — 10.7 ms per
down_proj-shaped copy x 56 layers x 7 weights = ~53 GB of redundant D2D traffic per
decode token. The isolated ic GEMM dispatch is only 21 us/call; virtually all of the
measured GEMM-group time was weight re-copying.

**Fix (F-M5a-5): Linear weights are stored TRANSPOSED (in, out) at the parameter level**
— the loader copies shard tensors transposed ONCE (`copy_(value.t())`), and every
forward uses the contiguous operand directly: no transpose, no per-call copies, zero
extra memory. Bitwise-transparent at the GEMM-input level (gate-B tiny re-PASS: worst
rel 8.07e-4, greedy MATCH unchanged).

| Metric | before | after | |
|---|---|---|---|
| qs decode | 1461 ms/tok | **332.9 ms/tok** | **4.4x** |
| long decode | 1462 ms/tok | **330.7 ms/tok** | |
| qs prefill | 432 ms/tok | **190 ms/tok** | 2.3x |
| long prefill | 5.1 ms/tok | **1.1 ms/tok** | 4.6x |
| ic GEMM group/step | 1479.7 ms | **135.1 ms** | 11x |
| ic allocs/step | 5683 | **2146** | |

Parity unchanged (KL 1.588e-3, argmax-eq 1.0) — the transposed load is numerically
transparent. Regressions re-PASS (selftest, M1 lifetime, M3 alloc-free).

**Post-fix profile** (mean ms/step): attn_bridge 94.6 · qkv 51.7 · ln 38.1 · gate_up 37.2 ·
qk_norm 35.1 · rope 28.1 · down 23.6 · residual 21.5 · o_proj 20.0 · silu 12.9 ·
kv_append 7.8 · lm_head 2.3 — no dominant stage remains; the residue is spread
per-op overhead + small kernels: **exactly the M4 capture domain**.

**Updated D' math**: eager denominator 333 ms/tok -> replay target <= 222 ms/tok.
Remaining gap to the native-TP4 68.7 band: single-card vs 4-GPU (4x the per-device
work), per-op dispatch (~1400 ops/step x ~20-40 us), and M=1 GEMM kernel efficiency —
all M4/M5b territory, no code defect.
