# FINDINGS — campaign shim-tp4-8b (AutoHelix, tj-112) · FINAL 2026-12-13 04:1x +08

## CAMPAIGN CLOSED — FLOOR ARM (plan stop arm 2)

**Six iterations traced, wall 697/766 → 163.81 ms/tok (4.3× total), the leg now
0.91× the traced TP1 reference (180.72) and 8.6× the native goal anchor
(18.9542).** The bounded lever list is exhausted with profiler-measured
ceilings; the structural owner (host dispatch — the facade op-ladder) is
project-scale per the TP1 ruling. The loop parks with a clean ledger (6
records, all real edit→observe cycles); the goal metric
`shim_tp4_decode_ms_tok ≤ 20.85` stands for whoever re-arms.

## Headline (updated 04:1x)

**iter-6 ACCEPT (L-ropecache): wall 163.81 ms/tok** (band 161.48/163.81) — the
rotary chain (~350 dispatches/step) replaced by per-position cos/sin rows
cached bitwise-identically. **iter-5 (L-normfuse): 165.85** — F.rms_norm
(bitwise-equal probe, ~10×/call) replacing the 8-op fp32 chain put the leg
BELOW the traced TP1 reference for the first time (0.88×). Cumulative:
697/766 → 215.75 → 205.79 → 193.57 → 165.85 → 163.81.

The shim seam leg **genuinely serves TP4** (M15b L-tp4 enabling lever +
L-procspine spine swap + L-syncbarrier + L-maskcache + L-normfuse +
L-ropecache, all landed): all R-H′ genuine-4-rank proofs, M12 loader gates,
and per-step cross-rank vote equality green on every measured run. Native
paged TP4 baseline: 18.9542 (pinned `08918765…`, goal
`shim_tp4_decode_ms_tok ≤ 20.85`).

## Ledger

| iter | lever | verdict | wall (ms/tok) | what |
|---|---|---|---|---|
| 1 | L-tp4 | constraint_failed (tp4-regression) | 697.23 / 766.49 (threads) | the seam serves genuine 4 ranks: R-H′ proofs green (8458 MiB ×4 cards, ranks 0-3), M12 reconstruction gate green (21 tensors), votes_match per step. H7 CONFIRMED: threads-mode GIL serializes ~1450 dispatches/rank/step + per-op sync ×4 + 72 allreduces/step. KEPT DEPLOYED (enabling harness). |
| 2 | L-procspine | **accept** | **215.75** (band ±2.7%) | per-rank WORKER PROCESSES (spawn, persistent, pipe-served steps) over torch.distributed nccl; −71% vs threads, far beyond noise. KEPT. |
| 3 | L-syncbarrier | **accept** | 205.79 (206.32/205.79, ±0.13%) | per-linear device sync → one-per-step; the F-M8-P1-8 race does NOT reproduce in processes mode (finding). |
| 4 | L-maskcache | **accept** | 193.57 (193.25/193.57, ±0.08%) | causal mask cached per (q_len, t_tot, dtype, device) — bitwise-identical; was rebuilt every layer every step (~180 ops/step). |
| 5 | L-normfuse | **accept** | 165.85 (165.85/175.96) | F.rms_norm fused ATen (bitwise-equal probe, ~10×/call) replaces the 8-op fp32 chain — first observations BELOW the TP1 ref. |
| 6 | L-ropecache | **accept** | 163.81 (161.48/163.81) | per-position cos/sin rows cached bitwise-identically (~350 dispatches/step removed). |

## Key findings

1. **m9 uid-file cross-process CCL bootstrap SEGFAULTS on this stack** — all 4
   ranks together, bisected (`/tmp/tp4_seg*.py` artifacts); the M9-M12 proven
   topology was same-process threads only. The m9 collective seam's anticipated
   backend swap is now real: processes-mode rides **torch.distributed nccl**
   (probe-verified 4-process bf16 allreduce).
2. **Threads vs processes spine**: identical math/classes; only the spine moved.
   The 3.8× → 1.19× swing attributes the TP4-shim wall almost entirely to
   python dispatch serialization (H7), not to collectives or kernels.
3. **Per-op device-wide sync cost measured**: 0.067 ms/op → at ~252 Linears/
   token ≈ **17 ms/token addressable** (upper bound at 1450 ops: ~97 ms/token) —
   L-syncbarrier (drop/trim the F-M8-P1-8 barrier in the TP path; correctness
   gates = votes_match + e2e sanity) is the next lever with a measured target.
4. **Bundle fixes landed** (autohelix-harness, live next reload): observe
   command_failed/reproduce returns leaked `exit_code: null` +
   `stderr_tail: undefined`; facts_visualize leaked `goal_met: undefined` —
   all rejected by the Cordis lossless-JSON output validator. Sanitized.
5. Deviation note (recorded per the refined contract): tool-routed observes of
   the DETACHED driver runs retrieve the completed run's output (the driver
   exceeds the ~600 s tool-shell cap at 697 ms/tok walls); the reference event
   stamps at retrieval — pin + integrity verified, wall tool-parsed.

## State

Baseline pinned ✓ · iter-1 traced ✓ · iter-2 traced ✓ · facts synced ✓ · review
page ✓ (`facts/review/index.html`, headline ratio 215.75, 2 iters) · OPEN: P3
hcTracer 4-rank vertex + per-rank pacing split, P4 L-syncbarrier / L-vocabshard,
goal `≤ 20.85` far (leg at 11.4× native).

## Floor arm — evidence (plan stop arm 2)

- **P3 vertex** (torch.profiler single profiled decode step, rank 0): the wall
  is host-dispatch-bound — ~175 ms/step across ~3000 aten calls (copy_ ×1121
  = 35.5 ms CPU, mul ×614 = 19.1 ms, mm ×253 = 13.4 ms CPU, mean ×145) + the
  AR lockstep tax 25.5 ms CUDA (72 × 354.6 µs effective vs 0.099 ms isolated —
  each collective gates on the slowest rank's arrival). Step-end sync
  0.75–3 ms. GPU kernels ~44 ms total (overlapped).
- **Bounded levers landed**: maskcache (−5.6%), normfuse (−14%), ropecache
  (−2.6%) — each beyond or at the noise edge, each kept.
- **Bounded candidates assessed out**:
  - L-vocabshard: the logits GEMM measures 0.751 ms CUDA/step — sharding
    saves ≤ ~0.6 ms, 7× below the ±2.7% band → unmeasurable, sub-noise by
    ceiling.
  - L-stitch-TP: the material clone barriers are model-file constructs
    (F-M8-P1-3 discipline — zero model-file edits) → spec-out-of-scope.
- **Structural owner**: host dispatch (the facade op-ladder) — the TP1
  campaign's project-scale ruling stands; the fix is facade-fusion (M15b
  project) or the WD vendor rebuild re-arming the C++-side levers.

## What re-arms the loop

1. Operator approval of the **facade-fusion project** (M15b-scale: fuse the
   op-ladder/aten churn — the ~120–140 ms/step host ownership).
2. **WD vendor rebuild**: kernel-bound arm + the C++ device-fetch lever.
3. Any new engine capability (e.g., graph capture on the shim path).

## FF track findings (2026-12-14, the REARM resolution) — the floor is broken

- **The wall moved**: captured serving (72 per-layer segment graphs per
  position, ARs eager between replays) — **30.49 ms/tok median** (3
  tool-routed observes 31.47/30.49/29.26, ±3.6%; ledger iter-7 accept) vs the
  eager 163.81 band: **0.186×, 5.4× off the eager floor**. Native reference
  18.70 (reproduced, 1.32% drift) → ratio 1.61× (was 8.6×). Goal ≤ 20.85
  not yet met.
- **The blocker was never the shim tier**: the p=256 SIGABRT that killed
  every CAPTURE arm reproduced in the EAGER control arm — root = the L-piecewise
  KV scatter reading the block size from the wrong axis (shape[2]=KVH instead
  of shape[1]), scattering KV to wrong blocks from slot 2 (self-consistent —
  all parity gates stayed green on scrambled KV) and writing OOB at slot 256.
  Two more serving bugs fixed the same day: the ctx table_t dangling address
  (first-replay abort) and the sweep block-table off-by-one (reshape at
  CAP_MAX=128). Every fix reproduced standalone in ff_capture_proto.py first.
- **Capture fidelity is PROVEN**: the 6-stage ops bisect (ln→qkv→qk-norm→rope→
  attn+append→o-proj) shows every shim op BITWISE capture-faithful, 4 ranks;
  captured-vs-eager parity is bitwise at p=8/96/128 and replay #2 ≡ replay #1.
- **The capture ladder** (correct KV, clean env): 163.76 → 100.60 (16
  positions) → 62.66 (64) → 32.49 (128) — monotone in coverage; replay ~27-30
  ms/step vs eager ~176 ms/step (G3, serving flow).
- **The KV-scatter lesson (general)**: a self-consistent bug (all paths share
  it) passes every parity/coherence gate — only an ABSOLUTE boundary probe
  (cross the storage boundary) or memory forensics exposes it. Boundary
  probes belong in the campaign's standing instrument set.
- **Run-to-run drift explained**: pre-fix reads hit uninitialized pool memory;
  post-fix the gates hold stable across runs.

## FF-M4 finding (2026-12-14): AR-in-graph — the goal crossed

- **hccl ARs DO survive CUDA-graph capture on this build** when captured on a
  dedicated side stream with warm-on-same-stream discipline (probe v2: all
  ranks 40960 = (1+2+3+4)×4096 at replay, deterministic). The 08:45 "nccl
  does not survive capture" probe was a stream-discipline artifact. Design
  law 4 is REVISED: ARs may live in the segment graphs; the requirement is
  (a) side-stream capture discipline and (b) a DEDICATED captured PG
  (probe v4: default-pg capture poisons later eager collectives — NaN).
- **P3-on-captured attribution** (INFINITORCH_M15_TP_PROF_REPLAY): the eager
  ARs were 48.7% of the replay step's CUDA time (72 × 143 µs = 10.31 ms) plus
  ~8.8 ms CPU dispatch and 144 device syncs/step; the graph-replayed GEMMs
  average ~20 µs. Folding the ARs into the layer graphs cut the serving wall
  from 30.49 → **14.90 ms/tok median (3 tool-routed observes, ±0.5%)** —
  0.80× the native reference; the campaign goal (≤ 20.85) is SURPASSED
  (ledger iter-8 surpass_stop; loop stopped; ship = operator).
- **Instrumentor's note**: the mis-written eager-AR verification (linear vs
  exponential accumulation) produced a false "broken after replays" signal —
  verify the expectation formula before trusting a probe's negative.
- **Cross-run token drift persists post-fix** (bf16 GEMM atomics — split-k
  nondeterminism): same-run parity/coherence gates all hold bitwise; cross-run
  equality was never a campaign gate.
