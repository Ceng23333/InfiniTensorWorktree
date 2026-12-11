# PLAN — F-3-boundary + dispatch-gap levers (shim single-card, chase InfiniLM native)

Created: 2026-12-08 · Basis: M7 confident ranking (`README-M7-ranking.md`),
trace diff (`TRACE-DIFF-20261208.md`), profile matrix (`README-M7.md`).
Tree basis: shim-v3 @ post-M6 (`RESULT.md` 328+ lines state), 0.6B + 32B/56L
single-card baselines gated.

## The lever (one sentence)
Remove per-op host dispatch from the decode loop until one token costs a
handful of graph replays; the shim is host-bound at ≈26 ms/tok of host work
(launch submit 11.28 + sync 8.15 + stream-create 6.12 + device queries 0.54)
against 8.15 ms/tok of device work — InfiniLM's whole step is 24.2.

## Lever queue (fact-ranked, risk-ordered)

### L1 — Stream + device-handle hygiene (zero risk, do first)
- Cache one stream per consumer class in `CapturedStaticDecoder` /
  `GraphCoordinator`; never create streams inside the step loop.
  Evidence: `hcStreamCreateWithPriority` ×96/window = 6.12 ms/tok.
- Cache the device handle/index (`hcGetDevice` ×15,855 = 2,265/token =
  0.54 ms/tok) in a module-level constant after `foreign_stream_attach()`.
- Effort: hours. Risk: none (host-only). Expected: **−6.7 ms/tok** (38.4 → ~31.7 @0.6B).
- Gate: G-L1 — 0.6B gate PASS unchanged; tracer shows 0 streamCreate /
  <100 getDevice in the replay window.

### L2 — GEMV orientation probe (independent, low risk)
- The shim's transposed-weight layout picks `b16gemvn` (6.01 ms/tok device);
  InfiniLM keeps (out,in) and hits `b16gemvt` (1.03 ms/tok). Probe ic GEMV
  orientation/kernel selection: bench both orientations on the exact decode
  shapes (lm_head 151936×hidden; qkv/o proj shapes) at bf16; if gemvt wins,
  add a layout/tunable to `tensor.matmul` + loader flag.
- Effort: half a session. Risk: low (benchmark first, adopt only on win).
  Expected device: **−5.0 ms/tok** at 0.6B (scales with GEMV share at 32B).
- Gate: G-L2 — microbench matrix recorded; adopted layout passes G-M4-3
  parity; measured ms/tok drop in the 0.6B gate.

### L3 — Numeric chase of the failed batched-rope (blocks L4)
- v2 batched-rope corrupted h silently (h_norm 2.457e4 vs 112.6) with correct
  shapes; post-scatter sync did not fix. Suspects: capture-time warmup
  pollution under the new execution order, or torch-writes→ic-read visibility
  across streams for upfront scatter (probe L validated only short-distance
  visibility).
- Method: probe-M-style per-stage numeric chase on the v2 execution order
  (gather loop / scatter / main loop), dumping h/q_rope/k_rope vs the known-
  good replica after each stage; bisect warmup-vs-step.
- Effort: 1 session. Risk: none (probe only). Output: root cause + the
  execution-order contract the capture path must honor.

### L4 — Token-level capture (the lever proper; blocked by L3)
- Move the remaining eager stitch (rope math, mask/cos writes, append
  pre-write, embedding, final norm+lm_head tail) into captured graphs: either
  per-layer fused segments or one per-token stitch graph + 56 layer graphs.
  Target host: ≤57 `hcGraphLaunch` + tiny residue ≈ **1–2 ms/tok** host
  (vs ≈26 today).
- Effort: 1–2 sessions after L3. Risk: medium (correctness — same class as
  the failed stretch attempt; gated per-step numeric chase first).
- Expected: 0.6B wall **~12–15 ms/tok** (device 8.15 + residual) — at/below
  InfiniLM native. 32B (54.8% eager fraction) scales similarly.
- Gate: G-L4 — G-M4-3 full parity at 0.6B AND 56L (16-token bitwise + 64-token
  near-tie-forf documented), alloc-free retained, wall ≤ InfiniLM reference.

### L5 — Fused vendor kernels (optional, after L4)
- ic exposes FusedAddRmsNorm / RotaryEmbedding kernels (InfiniLM trace);
  call via ic ops where shapes allow (B5 2-D rule) instead of
  norm+rot+copy sequences. Only after L2/L4 re-profile shows they rank.

## Execution order
L1 (hours) → L2 (half session) → L3 probe (1 session) → L4 (1–2 sessions,
gated) → L5 (optional). L1+L2 land independent of L3's outcome; L4 is the
big lever and waits for L3.

## Success criterion (milestone-level)
0.6B single-card wall ≤ InfiniLM native reference (24.2 ms/tok) with full
gate parity; 32B/56L ≤ 82 ms/tok (InfiniLM TP4 band) or documented why not.

## Bookkeeping
- Every lever: one addendum to RESULT.md + evidence JSON/log under
  `artifacts/postfix/` (L1: tracer before/after streamCreate/getDevice
  counts; L2: bench matrix; L3: stage-chase dump; L4: G-M4-3 reruns).
- Tree hygiene: each lever patches with backup `*.bak-<lever>`; gate rerun
  before freezing.

## EXECUTION STATUS (2026-12-08 session, post-kickoff)

### L1 — CLOSED (corrected attribution, no adoption)
The "6.12 ms/tok stream-create churn" was a trace-amortization artifact: ONE
42.6 ms burst of 96 `hcStreamCreateWithPriority` per process (lazy vendor
pool init, trigger = first readback after replay begins; bounded by
hcDeviceSynchronize). Not hoistable (v1 sync + v2 D2H-readback warmups tried,
both still fired in-window); gate timing (`ms_cap[-10:]`) never included it.
`hcGetDevice` storm (0.54 ms/tok) is vendored-hcPytorch-internal — vendor
ticket. Patches reverted; tree re-gated PASS 38.1 ms/tok.
**Revised steady-state leftover (0.6B): launches 11.28 + syncs 8.15 +
getDevice 0.54 + graphLaunch 0.64 ≈ 20.6 ms/tok host vs 8.15 device.**

### L2 — CLOSED (KEEP-MATMUL-KN, no adoption)
`linear_` (N,K HF layout) is supported and numerically identical but SLOWER
per small GEMV (0.0345 vs 0.0198 ms; lm_head equal). `matmul_` strictly
requires (K,N) — mismatched shapes trip the ATU/Xnack fault class. Packed
path (`linear_packed`) not exposed to the binding. Shim GEMVs are
DRAM-latency-bound (~200 GB/s vs 1.6 TB/s lm_head); InfiniLM's 1.03 ms/tok
implies engine-internal packed kernels. Vendor notes filed (expose pack API;
cache hcGetDevice in dispatch).

### L3 — CLOSED (root cause + L4 contract)
Batched-rope v2 corruption = **program-order data-dependency violation**:
the reorder launched `proj_{li}` before `mlp_{li-1}` wrote `h` (proj reads h
via ln[li]); L0 bit-identical in all variants, L1+ garbage; sync irrelevant.
staging_math_only (original order, staging-source math) PASSES bit-exactly.
Refuted: capture-warmup pollution, cross-stream visibility.
**L4 contract**: (1) proj_li after mlp_{li-1} in stream order (or fused with
it); (2) rope writes stay per-layer in order — to remove them from eager,
fuse rope INTO the proj graph (ic ops), don't reorder; (3) ic→torch staging
mid-interleave is bit-safe. Details: `L3-ROOTCAUSE-20261208.md`.

### L4a — LANDED (order-preserving rope hygiene; first slice of L4)
Pre-staged static rope state at capture (cached per-head weight views —
drops 2L per-step ic→torch wraps) + fused rotate: `x*cos + swapcat(x)*sin_neg`
with negsign folded once per step (IEEE sign-flip exact; one swapcat per
tensor instead of neg+cat per layer). Contract-compliant (order untouched).
- Bit-parity: probe `l4a_probe.json` bit_match=true vs real step (tokens
  [13,576], h_norms exact over 2 steps).
- Gate 0.6B: **PASS, parity=True, 33.5 ms/tok (was 38.1–38.4), 5.18×
  (was 4.55×), alloc-free retained**. Patch backup `.bak-L4`.
- In-graph rope (full L4) blockers recorded: ic narrow views as segment
  operands crash (v1 finding); per-head rms_norm needs (·,·,HD) shapes the
  matmul output can't provide without views; candidate path = embedding_-
  as-gather with precomputed swap-ids (all full tensors) — untested.
- **Gates (2026-12-08 17:55)**: 0.6B PASS 33.5 ms/tok 5.18× parity=True
  alloc-free ✓ · hcTracer re-run PASS parity=True, traced replay 46.2 ms/tok
  (pre-L4a traced 50.3–53.6), launches/segment 7.65→7.19 (−6%); the main
  saving is the removed 56 per-step ic↔torch weight wraps (~4.6 ms/tok host).
  32B/56L: **103.8 ms/tok, 3.03× (from 112.8 / 2.79×)** — 14/15 captured
  steps bitwise == eager; step-15 fork (111344 vs eager 119703) is the SAME
  recorded bf16 near-tie class (F-M5a-2, gap 0.125 per probe P at
  M4-continued; L4a is value-independently bit-exact, so the captured path
  inherits the pre-L4a values and the fork with them). Strict-parity flag
  False documented per the M4-continued precedent.
- 32B strict-FAIL note: the gate's bitwise criterion flags the documented
  near-tie; same interpretation as the frozen M4-continued record. Optional
  re-confirmation: probe-P top-2 margin at the flip.

