# RE-ARM SUB-MILESTONES — shim-tp4-8b floor follow-up (facade-fusion + WD vendor)
# Created 2026-12-13 04:1x +08 · parent: PLAN-M15b-SHIM-TP4-AUTOHELIX-LOOP-20261212.md
# Campaign parked at 163.81 ms/tok (iter-6, floor arm recorded; ledger clean, 6 records)

## Where the loop parked (the evidence base)

Wall **163.81 ms/tok** = **0.91× the traced TP1 reference** (180.72), **8.6× the
native baseline** (18.9542, pinned `08918765…`, goal ≤ 20.85). The P3
torch.profiler vertex decomposed one decode step per rank (~220 ms fwd):

| component | measured | status |
|---|---|---|
| host dispatch (~3000 aten calls: copy_ ×1121 = 35.5 ms CPU, mul ×614 = 19.1 ms, mm ×253 = 13.4 ms, mean ×145 = 7.2 ms, add ×325 = 12.5 ms) | **~175 ms — THE WALL** | structural = facade-fusion |
| nccl allreduce lockstep tax (72 × 354.6 µs effective; 0.099 ms isolated) | 25.5 ms CUDA | shrinks when dispatch shrinks |
| GPU kernels (all, overlapped) | ~44 ms | floor |
| step-end sync | 0.75–3 ms | done (L-syncbarrier) |

Landed levers already reclaimed: maskcache (−5.6%), normfuse (−14%), ropecache
(−2.6%), syncbarrier, procspine (−71%). The aten::mm math (253 GEMMs) is
required compute; everything else above is dispatch overhead that a captured
(fused) execution removes wholesale.

---

## TRACK FF — Facade-fusion (precise definition)

**What it is**: eliminate the ~120–140 ms/step per-rank host-dispatch ownership
by **capturing the ruleset model's decode step into CUDA graphs and replaying
them**, instead of dispatching ~1450 python ops per token. This is the M14
captured-TP4 discipline (`vendored_vllm/m9_tp4_captured.py` + `tests/m9ccl.py`,
gate-proven M9–M12: bitwise captured-vs-eager parity, votes_match per step,
span-based capture with lazy rebuild) **ported to the M15 ruleset model**
(`vllm_qwen3_model_v3` + `PagedAttentionIL` + the gm84 pool) — a NEW capture
layer in the editable shim tree; the frozen captured modules are NOT edited and
zero model-file edits are made.

**Why it is the fix for this exact wall**: the profiler shows the wall is
python dispatch, not GPU work (kernels ~44 ms, overlapped). Capture removes
python from the steady state: one graph replay per token per rank. Precedent
numbers are in-tree: the captured engine served the CP track with the same
fork/cards/pool discipline.

**Why it was never a lever**: capture needs per-context span buckets, static
buffer seeding (ctx/table/slots into pre-allocated device buffers), lazy
span rebuild, and parity infrastructure — a design project (B6 "capture OFF"
was an *accepted M15 restriction* because the engine's graph knobs are
InferEngine-internal and never reach the duck-typed shim branch).

### FF-M0 — Capture integration design (CORRECTED + REFINED 2026-12-13 08:4x)

**FF-M0 is now REVIEW/ADOPT of the refined design** — the segment map, stream
plan, memory plan, and wall budget are already written:
[DESIGN-shim-tp4-leg-foreign-refined-20261213.md](DESIGN-shim-tp4-leg-foreign-refined-20261213.md)
(§2 segment map, §2.2 stream/memory, §3 budget). Its §1 HISTORY MANIFEST is the
anti-forgetting instrument the operator required: every future profiling/design
round must reconcile identified sinks against it before proposing levers.

**FF-M0 deliverable (shrunk)**: confirm the per-layer segment split (pre =
ln1→qkv→qk-norm→rope→scores→pool-append; AR eager; post = o→+res→ln2→mlp→AR→+res;
final norm→logits) against the five design laws; size the span/arena per rank.
**Gate**: segment map signed off against the manifest; ~½ session.

**Operator correction, on the record (2026-12-13 08:3x)**: the historical
M0–M4 milestones ALREADY proved the stream, allocator, and graph-segment
machinery across infinicore and torch at the foreign interface — the earlier
"five structural blockers" framing was wrong. The solved mechanisms, all in the
editable interface:

| capability | proven in | mechanism |
|---|---|---|
| streams ic↔torch | M2 | `infinitorch.services.foreign_stream.foreign_stream_attach` — the ONLY stream mechanism; stream contract proven in M0 (fork serializes same-stream torch/ic, F-2) |
| allocator ic↔torch | M1+M3 | `ForeignTensor` POD zero-copy both directions (`C.from_blob`/`strided_from_blob` in, DLPack out); arena allocator |
| graph segments | M4 | `infinitorch.services.graph.GraphCoordinator` (registry/lifecycle/stitch); executed per-layer in `m9_captured_paged.py` (`pre_{li}`/`post_{li}` torch CUDA graphs) |

**The design laws that carry over verbatim** (from `m9_captured_paged.py`):
1. **Torch-only whole-layer graphs** — mixed torch+ic closures corrupt; ic GEMM
   segments are replaced by torch matmuls on the SAME (in, out) wT (weights
   pre-transposed OUTSIDE the graph).
2. **`foreign_stream_attach()`** as the only stream mechanism; ordering carried
   by the M0 stream contract; `ictx.sync_stream()` + one
   `torch.cuda.synchronize()` at the step boundary.
3. **Retained fixed-address foreign handles** for the ic pool views — wrapped
   ONCE before any recording (ic graphs reject non-fixed addresses).
4. **Eager between replays** — the ARs (nccl) and feed stay in the eager glue
   (dissolves the nccl-in-graph risk from the earlier draft).
5. **Capture-corruption ladder** fallback granularity (M9CAP4_GRAN class) +
   lazy span rebuild with `lazy_positions` accounting.

**FF-M1 probe result (2026-12-13 08:45, decisive)**: **nccl all_reduce does NOT
survive CUDA-graph capture on this fork** — 4-proc probe (`/tmp/tp4_ar_capture_probe.py`):
a captured `td.all_reduce` records without executing (`ar_in_graph=False` on all
ranks; eager ARs exact). Consequence: **law 4 is structural** — capture segments
must be sliced BETWEEN the ARs, via a **piecewise runner** (harness-side, model
file untouched) reproducing `Qwen3DecoderLayer.forward`'s exact op order:
**segA** = ln1(fused) → q/k/v → qk_norm → rope → scores(cached mask) → pool
append → o_proj **partial GEMM** → *eager AR* → **segB** = +residual →
post_ln(fused) → gate/up → silu·mul → down **partial GEMM** → *eager AR* → next
layer (the runner calls the ruleset modules' pieces; tp_row linears gain
`.forward_partial()`). Per step: 72 replays + 72 eager ARs (~7 ms) + ~150 glue
ops. FF-M1 is REDEFINED as the 4-proc prototype of this runner — parity vs the
deployed iter-6 eager path + replay-wall gate.

**Sequencing (operator direction 2026-12-13 08:43)**: facade-fusion IS the
reimplementation — FF-M0→M3 then a FRESH profiling round (≥3 tool-routed
observes + P3 profiler snapshot on the captured path + noise band). **WD moves
OFF the critical path** (the refined path is bridge-tier-only, laws 1/5 — no
enum-crossing dependency): WD-M0 (handoff package) runs
parallel-when-convenient; WD-M1/M2 DEFERRED until after the fresh profiling
(they re-arm only the E2/H6 diagnostic question and the vendor device-fetch
lever).

**FF-M0 deliverable (shrunk)**: map the `pre_{li}`/`post_{li}` segment pattern
onto the ruleset layer list (per layer: pre = ln1→qkv→qk-norm→rope→scores;
post = o→AR→ln2→mlp→AR), enumerate the eager glue (feed, ARs, appends, argmax),
size the span/arena per rank. **Gate**: segment map reviewed against the five
design laws; ~½ session.

### FF-M1 — Single-layer capture prototype (decisive) — **PASS 2026-12-13 12:5x**
- 4-proc piecewise captured runner (`tests/ff_capture_proto.py`): **G1** op-order
  replication green (piecewise tokens == face.step, 4 ranks × 2 spans); **G2**
  parity green (captured token == eager token, 3 trials × 4 ranks; logits
  bitwise-false = near-tie class, recorded not gated); **G3 replay wall
  20.033 ms/step vs eager 170.219 = 8.5×**, identical across ranks.
- Capture discipline settled empirically: per-layer segment graphs on a shared
  graph pool + explicit per-rank capture stream (F-M9-14) + ARs eager between
  replays + sync-before-collective; `from_torch` ic-runtime C calls and rope
  D2H are NOT capture-safe → capture-mode wrapper-free regions + host-known
  capture position.
- **Next**: FF-M2 serving integration (per-position span sweep, ctx-buffer
  indices, captured_step as the serving path), then FF-M3 campaign arm +
  fresh profiling.
- Build the ruleset model on one card; capture the mapped `pre_/post_` segment
  set for a T=1 decode step at a fixed span; replay; **bitwise parity
  captured-vs-eager** on fixed prompts (the m9 `_parity_probe` discipline),
  plus near-tie recording if bf16 forks appear.
- **Artifacts**: `tests/ff_capture_proto.py`, parity record in `profile/`.
  **Gate**: parity green + replay wall < eager wall (else stop and re-study).

### FF-M2 — 4-rank integration (2–3 sessions)
- Per-rank capture in the worker processes; span barriers + lazy rebuild with
  `lazy_positions` accounting (0 lazy builds in measured traffic — the m11
  rule); nccl allreduces stay EAGER between segments (design law 4).
- **Artifacts**: `shim-v3/ruleset_capture.py` (editable, new), worker wiring in
  `shim_engine.py`. **Gates**: votes_match per step; R-H′ proofs; M12 loader
  gate unchanged; INFINITORCH_M15_TP_TIMING shows fwd ≈ replay-only.

### FF-M3 — Campaign integration + measure (1–2 sessions)
- `CAPTURE=1` arm in `tests/shim_tp4_observe.sh` (diag_capture=1 line);
  ≥3 tool-routed observes vs the 163.81 band (±2.7%).
- **Gate**: sanity 10/0err/1280tok; verdict per R-E. **Target band** (honest):
  dispatch removed → wall ≈ GPU (~44 ms incl AR) + replay/IPC + client pacing →
  **~110–130 ms/tok expected; anything ≤ 163.81 is accept; > = metrics_reject
  + revert**.

### FF-M4 — Records (≤1 session)
- Ledger iteration(s) with full vertex provenance; FINDINGS/STATUS/facts/review.

**FF risks (post-correction)**: the capture-corruption ladder exists precisely
because segment mis-capture corrupts (the ladder is the mitigation, proven);
span-rebuild cost during long contexts (m9 measured it as lazy-build spikes
outside measured traffic); memory (graph pool per rank — sized per the m9
arena discipline). The earlier nccl-in-graph risk is DISSOLVED (design law 4:
ARs eager between segments).

---

## TRACK WD — Vendor coherent rebuild (precise definition)

**What it is**: the **vendor's own** upstream build of the InfiniLM runtime
that (a) upstreams the E2 `mha_kvcache` exposure source patch (ops.hpp
include/bind + python wrapper — already staged in the vendor tree), and (b)
fixes the **cross-module pybind enum registration** that blocks the binding
(`Device.Type` does not unify across `_infinicore`/`_infinilm` — the M15 R-D
failure class, reproduced by our S4 same-toolchain rebuild: `_infinilm`
compiled but failed the enum smoke PRE-SWAP; deployed runtime untouched,
restored + md5-verified `5a50787a…`).

**Why it cannot be self-served**: the pod has no git; the vendor track owns the
build/co-sign flow (WD.1–WD.4 of PLAN-M15-wrapup-20261212.md); and a local
hand-rebuild is forbidden in-loop (R-G) because the runtime is shared with the
NATIVE path — the pinned baseline family itself. This is a **blocked → external
dependency** track: we prepare the package, then verify when their build lands.

**What it re-arms**: the E2 kernel-bound decode arm (H6: is kernel-bound
faster than fallback at TP4? the TP1 hint said kernel-bound was SLOWER at
196.66 vs 182.54 — never re-measured), H2 (fused attention kernel presence),
and the C++ device-fetch lever (`hcGetDevice` 7.37M/507 steps — vendor-layer,
present in the native trace too).

### WD-M0 — Vendor handoff package (≤½ session, local work)
- Assemble: the E2 exposure source patch (idempotent, additive-only), the S4
  enum-smoke failure evidence, the R-D bisect record, md5 provenance chain
  (`5a50787a…` restored state), and the acceptance test the vendor build must
  pass (enum unification + op-name regression list).
- **Artifacts**: `profile/wd_handoff/` package. **Gate**: package complete +
  acknowledged by the vendor track (their confirmation, recorded here).

### WD-M1 — Vendor build lands on the pod (EXTERNAL — vendor latency)
- **Gate (ours, tool-routed)**: enum smoke green; md5 provenance recorded;
  native canary import OK; `autohelix_baseline_reproduce` on
  `shim-tp4-8b/baseline.json` reproduces within 8% (the native family must not
  move — 18.9542 anchor).

### WD-M2 — Kernel-bound re-measure at TP4 (S4 becomes a plain observe)
- `INFINITORCH_M15_E2=1` + `VLLM_COMPAT_IL_REQUIRE_IL_KERNEL=1` in the driver's
  E2 arm; tool-routed observes; the H6 question answered with real numbers.
- **Gate**: sanity 10/0err/1280tok; `diag_kernel_bound=1`; verdict recorded
  (diagnostic — never a gate); H6 closed.

### WD-M3 — C++ device-fetch lever (candidate, post-M2)
- Re-profile: `hcGetDevice` density post-rebuild → if the vendor layer still
  churns, the lever is a vendor ask, not a shim edit (out of loop scope).

**WD risks**: vendor queue latency (outside our control); enum fix may change
op signatures (M1's regression list guards); the E2 arm remains DIAGNOSTIC —
kernel-bound vs fallback is a recorded comparison, never the baseline.

---

## FF-M1b RESOLVED (2026-12-14 0x:xx +08): CAPTURED MECHANICS ARE CORRECT — the blocker reattributed

The 2026-12-13 conclusion ("the captured serving cannot be made correct without
eliminating the shim tier from the captured regions") is **REFUTED at proto
scale**. The captured-vs-eager divergence was TWO FEED-WIRING BUGS in the proto,
not shim-tier capture incompatibility:

1. **Layer-0 input address**: the capture chain built layer-0's input as
   `s_hidden0.clone()` — a DIFFERENT address from the static the replay fed
   (`s_hidden0.copy_(emb)`), so every captured replay computed layer 0 on an
   all-zeros embedding (deterministic, TP-coherent, wrong — the "~50× small
   post-AR sum" signature). Fix: capture layer-0's input from the static itself.
2. **Residual-chain address**: the capture chain carried segA's `res_out` to the
   next layer instead of segB's accumulated `resB_out` — layer 1's residual
   baked to layer 0's original-input address (which replay overwrites with the
   embedding) → divergence at layer-1 segA (close-but-wrong sums). Fix: chain
   `resB_out`.

How they were found (the instrumentation that worked — keep this protocol):
- **Aligned 72-sum vectors**: the earlier dumps compared a 72-entry eager vector
  (segA AND segB post-AR) against a 36-entry captured vector (segB only) —
  meaningless. Both paths now dump segA+segB post-AR sums (72 entries).
- **Position-matched G2 (the mechanics gate)**: both paths at past=SPAN, same
  token, same pool state (the serving-flow A/B is CROSS-POSITION — the span
  graphs bake slot/rope/window for SPAN, a scope law, not a break).
- **Per-op bisect**: layer-0 segA decomposed into six chained sub-graphs
  (ln → qkv → qk-norm → rope → attn+append → o-proj); per-op sums eager vs
  captured — **every shim op bitwise capture-faithful, on all ranks**
  (`broken: []`), while the full chain diverged → the break was wiring, not ops.

**Verdict (instrumented, 4 ranks, 2026-12-14)**:
- `g2_span` (p=128): **BITWISE GREEN** — token match (2685), all 72 sums
  identical, first_div_idx null.
- `g2_span_r2`: replay determinism green (replay #2 ≡ replay #1 bitwise).
- `g2_pos` (p=96, p=8): **BITWISE GREEN on all 4 ranks** — per-position
  capture+replay correct across different windows/slots/rope rows. THE FF-M1b
  GATE (multi-token captured correctness) IS PASSED at proto scale.
- G3 holds: captured ~27.3 vs eager ~185 ms/step (6.8×) in the serving flow.

**Reattribution consequence for FF-M2**: the serving capture_range abort cannot
be blamed on "shim ops can't be captured" — the ops are capture-faithful and
per-position sets build+verify fine at proto scale. The serving blocker is a
CONCRETE cause in the capture_range flow (scale/pools/context), now under the
FF-M2b isolation matrix (CAP_MAX=1 × LAZY × POOL backend, per-position
BEGIN/END logs deployed in shim_engine). The serving-flow A/B fork at token 1
in the proto is EXPECTED (span graphs replayed at positions 5..53 — the scope
law), and the serving design's per-position capture is the fix direction.

## FF-M2c + FF-M3 RESOLVED (2026-12-14 00:0x +08): CAPTURED SERVING LANDS — 30.49 ms/tok (5.4× off the eager floor)

The 2026-12-13 "terminal floor / blocked" state is FULLY RESOLVED. The captured
serving serves end-to-end and moves the campaign wall from the eager 163.81
band to **30.49 ms/tok median** (3 tool-routed observes 31.47/30.49/29.26,
band ±3.6% — ledger iter-7, accept).

### The three serving bugs (each reproduced standalone in the proto, then fixed)

1. **Pool-axis scatter bug (THE blocker — refutes the shim-tier conclusion)**:
   the L-piecewise device-index KV scatter read the block size from the WRONG
   axis — `pool_k.shape[2]` (=KVH=2) instead of `shape[1]` (=block size 256) in
   the (NB, BS, KVH, D) pool layout. Consequences: every slot ≥ 2 was appended
   to a WRONG block (self-consistent across piecewise/face/captured — which is
   why every parity gate stayed green while outputs drifted run-to-run on
   uninitialized pool reads); at slot 256 the scatter wrote block 128 == NB →
   **the out-of-bounds illegal access** = the p=256 SIGABRT that killed the
   CAPTURE arms AND the eager control identically (the nccl watchdog surfaces
   it; nccl is the messenger, not the cause). Found by per-layer + per-module
   forward wrappers around a standalone boundary sweep (past=250..258): the
   append logged `b=[128] o=[0]` at slot 256. Fix: `bs = pool_k.shape[1]`.
2. **ctx tensor retention (dangling address at first captured replay)**: the
   captured graphs bake ADDRESSES of the feed-ctx device tensors; only
   `slots_t` was retained-in-ctx — a later feed freed `table_t` → the graphs'
   gather read freed memory. Fix: `table_t` retained-in-ctx like `slots_t`
   (st["table"] built BEFORE capture, ctx repointed, refreshed from the fresh
   feed at replay).
3. **Sweep block-table off-by-one**: the capture sweep's bundle built
   `block_tables=[range((p+255)//256)]` — omits the appended token, one block
   short at exactly p=256 (total 257 rows need 2 blocks) → reshape error at
   CAP_MAX=128. Fix: `(p+256)//256`.

Isolation ladder that localized them: CAP_MAX=1 + LAZY=0 (captures clean,
first replay killed) → replay stage logs (all layers complete, wedge moved to
the eager step AFTER a replay) → the EAGER control arm reproduced the wedge
(the bug was never capture-specific) → proto boundary sweep (reproduced the
SIGABRT standalone) → module-level logs named the append.

### The measured ladder (correct KV, clean env — driver debug made opt-in)

| arm | wall (ms/tok) | note |
|---|---|---|
| eager (CAPTURE=0) | 163.7593 | sanity 10/0err/1280tok — in the iter-6 band |
| CAP_MAX=16, LAZY=1 | 100.5979 | sanity green |
| CAP_MAX=64, LAZY=1 | 62.6566 | sanity green |
| CAP_MAX=128, LAZY=1 | 32.4877 manual; **30.49 median** (3 tool-routed) | ledger iter-7 |

vs the native paged reference 18.7039 (baseline reproduce, drift 1.32% ≤ 8%):
**1.61×** (was 8.6×). Goal ≤ 20.85 NOT met — the loop continues on the
remaining glue (each replay still carries 72 eager ARs + syncs + ~150 glue
ops; the proto's G3 replay floor is ~27 ms/step).

### Design constants (the serving capture configuration)

`INFINITORCH_M15_TP_CAPTURE=1 TP_CAP_MAX=128 TP_LAZY=1 TP_SWEEP=16`:
per-position lazy capture at first decode hit + a 16-position sweep batch per
prefill (bounded so the sweep never trips the probe's client read timeout —
a 32-position single-batch sweep does), 16-position chunk pools (F-M9
discipline), positions key their graphs; subsequent requests replay.

### Also recorded (secondary)

- Run-to-run token drift at small positions in the proto (pre-axis-fix): the
  scrambled-KV reads hit uninitialized pool memory — explains earlier
  G1-value drift between runs; post-fix the gates hold stable.
- The serving-flow A/B fork at token 1 in the proto is the span-baking scope
  law (span graphs replayed at non-span positions), not a mechanics break —
  per-position capture (the serving design) is the fix and it works.

**The 2026-12-13 FF-M2b crash-class record (RETAINED for history, re-attributed)**:
systematic elimination across 4 capture attempts (chunked pools, capture-stream
allocation, persistent ctx buffers, device-index scatters, per-rank capture
streams, full sync discipline — each fix verified in isolation) still showed
the illegal access/StreamCaptureImplicit class, and the HT runtime trap
(index_put memory violation) was attributed to "the shim tier's own execution
machinery". **That attribution was WRONG**: the same crash class reproduced in
the EAGER control arm (no capture at all) — the root was the pool-axis scatter
bug (fixed above), plus the ctx-retention and off-by-one bugs. The captured
regions of the ruleset path are recorded coherently by torch.cuda.graph on
this build (the ops bisect proves every shim op capture-faithful); the m9
pure-torch precedent was a red herring for THIS path.

## FF-M4 (2026-12-14 00:4x +08): AR-IN-GRAPH — GOAL SURPASSED — 14.90 ms/tok (STOP RULE MET)

**The loop is STOPPED per the campaign stop rule**: 3 tool-routed observes
**14.8658 / 15.0402 / 14.9043** (median **14.90 ms/tok**, band ±0.5%) —
**0.80× the native paged reference** (18.7039, baseline reproduced 2026-12-14,
drift 1.32%) and 0.091× the eager iter-6 band. Goal ≤ 20.85 SURPASSED.
Sanity 10/0err/1280tok + R-H′ proofs + coherent votes on every run.
Ledger iter-8 `surpass_stop`. **The ship decision is the operator's.**

### Design law 4 REVISED (the enabler)

Law 4 ("ARs eager between segment replays") was based on the 2026-12-13 08:45
probe. **Probe v2** (`/tmp/ar_cap_probe2.py`) proved that hccl ARs captured on
a DEDICATED side stream (warm-on-same-stream, F-M9-14 discipline) **execute
correctly at replay** — the old probe was a stream-discipline artifact.
**Probe v4** established the second requirement: in-graph collectives need a
**DEDICATED captured PG** — capturing ARs on the default pg poisons its later
eager collectives (the NaN run). Probe v3 scaled it: 36 captured ARs replay
36/36 correct.

### The landing

- Serving: `_capture_at` captures **ONE graph per layer = segA → ar_g → segB
  → ar_g** (36 graphs/position, dedicated `_AR_GPG`, 16-position chunk pools);
  `_captured_replay` launches 36 back-to-back replays — **zero eager ARs,
  zero per-layer syncs** (stream ordering carries the chain).
- Proto gates (FF_AR_IN_GRAPH=1): g2-span BITWISE (finite sums, first_div
  null), replay-deterministic, g2-pos bitwise at p=8/96, boundary probe
  250–258 clean; proto G3 **14.40 ms/step vs 183.25 eager**.
- P3-on-captured (the attribution that chose this lever): eager ARs were
  **48.7% of the replay step's CUDA time (10.31 ms)** + 8.8 ms CPU dispatch +
  144 syncs/step; graph-replayed GEMMs ~20 µs each. Hook:
  `INFINITORCH_M15_TP_PROF_REPLAY=<N>` (deployed in shim_engine).

### Session ladder (eager floor → goal)

| step | wall (ms/tok) |
|---|---|
| eager iter-6 band | 163.81 |
| eager on corrected KV | 163.76 |
| CAP128 (iter-7, ARs eager) | 30.49 |
| **CAP128 + AR-in-graph (iter-8)** | **14.90** |

Cumulative vs native: 8.6× → **0.80×**. The captured serving beats the native
paged path per token on this stack.

### What remains (post-stop, for the operator)

- **Ship decision** — the wall is proven through the campaign's own
  tool-routed pipeline; note the KV-scatter fix means tokens are now computed
  on CORRECT kv — an eval/quality pass is the natural next ask.
- Optional polish: sweep TTFT amortization, CAP_MAX beyond 128, WD-M0
  (deferred, unaffected).

## STATE AFTER FF-M2c (2026-12-14): THE FLOOR IS BROKEN, THE LOOP RE-ARMS

- **FF-M0/M1/M1b**: DONE — design, segment map, piecewise captured runner;
  mechanics + replay speed PROVEN; captured-vs-eager BITWISE parity at
  p=8/96/128, replay-deterministic, per-op capture fidelity proven.
- **FF-M2/M2c**: DONE — the captured serving serves end-to-end (the three
  serving bugs fixed; see FF-M2c above).
- **FF-M3**: the arm measured — 30.49 ms/tok median (3 tool-routed observes,
  ledger iter-7 accept); 1.61× native (was 8.6×); goal ≤ 20.85 NOT met yet.
- **The eager serving state**: 163.81 band, TP-coherent, ledger records 1–6 —
  standing, and now also boundary-safe on correct KV.
- **Next levers on the captured path**: the remaining ~30 ms = 72 eager ARs +
  syncs + ~150 glue ops per step; candidates: AR batching/coalescing,
  replay-glue slimming, wider capture (prefill chunks), sweep amortization.

## TRACK INTERACTION

- FF is independent of WD (FF runs on the fallback arm; WD re-activates the E2
  diagnostic arm). Both write to the same ledger/baseline; both keep the
  native family frozen.
- Either track alone re-arms the loop; FF moves the wall, WD answers the
  kernel-bound question and unblocks the vendor-layer lever.
- The pinned baseline (`08918765…`, 18.9542, goal ≤ 20.85) is standing for
  both; `autohelix_baseline_reproduce` re-checks it at each re-arm.

## Milestone table (IDs → gate → artifacts)

| id | track | gate | artifacts |
|---|---|---|---|
| FF-M0 | facade-fusion | design complete, no unknowns | profile/ff_m0_design.md |
| FF-M1 | facade-fusion | bitwise/near-tie parity + replay faster | tests/ff_capture_proto.py + profile/ |
| FF-M2 | facade-fusion | votes + proofs + 0 lazy builds in traffic | shim-v3/ruleset_capture.py |
| FF-M3 | facade-fusion | sanity + R-E verdict vs 163.81 band | tool-routed ledger record |
| FF-M4 | facade-fusion | records | ledger/FINDINGS/STATUS/facts/review |
| WD-M0 | WD | package acknowledged | profile/wd_handoff/ |
| WD-M1 | WD | enum green + native reproduce in band | provenance record |
| WD-M2 | WD | H6 answered (kernel_bound=1 observes) | tool-routed ledger record |
| WD-M3 | WD | device-fetch re-profile | vendor ask or close |### FF-M2 status (2026-12-13 18:4x): integration built — BLOCKED on a CUDA-level worker abort

The piecewise captured serving is INTEGRATED into the processes workers
(env-gated INFINITORCH_M15_TP_CAPTURE=1): lazy per-position capture_range after
each prefill, position-keyed captured replay, ARs eager between replays with
sync-before-collective, ic-arena pools (law 3), F-M9-14 stream+shared-pool
discipline, G1 replication insurance at worker init.

**BLOCKER**: with CAPTURE=1, the workers die with a HARD CUDA-level abort
during the multi-position capture_range (~2 min in; no Python traceback — the
coordinator's pipe resets, ConnectionResetError; the server step loop dies).
Reproduces on every CAPTURE=1 attempt (14:56, 15:17, 18:28). The EAGER fallback
(CAPTURE=0) serves correctly (the campaign band, TP-coherent).

The FF-M1 standalone proto (single-span capture, 4 standalone procs) did NOT
hit this — the delta: multi-position capture_range + the ic-arena pool in the
WORKER context. Next (FF-M2b): CUDA_LAUNCH_BLOCKING per-position isolation,
single-position capture_range probes, and the m9 captured engine's warm
discipline comparison (m9_tp4_captured warm(): spans on dedicated streams with
explicit syncs). The eager iter-6 serving state (163.81 band) is UNAFFECTED and
remains the deployed path; CAPTURE=1 is opt-in.

**FF-M2b progress (2026-12-13 19:0x)**: bounded chunked capture_range deployed
(chunks of 16 positions, per-chunk graph pools + streams — the F-M9 pool-growth
mitigation; 64-position capture cap, tail positions eager). En-route fixes: the
worker's `torch.cuda.CUDAGraph` alias (the worker imports torch as _torch),
`_capture_at` parameterized for per-chunk pools. The CUDAGraph-alias fix is
deployed but UNVALIDATED (the last run predated it) — the next round reruns
the CAPTURE=1 arm with the fix in place; if the CUDA abort persists, the next
step is CUDA_LAUNCH_BLOCKING + per-position isolation to pin the aborting call.


