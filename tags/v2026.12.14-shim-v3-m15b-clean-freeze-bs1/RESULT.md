# RESULT — shim-v3 M1 + M2 + M3 + M5a + M4-core (frozen 2026-12-07, tj-112)

Tree: `/private/zenghua/worktrees-xstream-20261207/shim-v3/` · spec/plan (reconstructed):
`notes/MILESTONE-shim-v3-static-kv-20261207.md` / `notes/PLAN-shim-v3-execution-20261207.md` ·
evidence logs: `README-M1.md`, `README-M2.md`, `README-M3.md`, `README-M5a.md`, `README-M4.md` · takeover marker:
`TAKEOVER-20261207.md`

## Gate verdicts — G-M1: **ALL GREEN**
| Gate | Verdict | Numbers |
|---|---|---|
| G-M1-1 functional differential | **PASS** | 20 cases, 0 failed (infiniops backend): fp32 elementwise + matmul bit-exact (0.0) vs torch; bf16 exact; zero-copy symmetry both directions (ptr identity + mutation visibility); foreign `out=` correct |
| G-M1-2 ordering on foreign memory | **PASS** | 0/20 raced plain, 0/20 with stream attach — no sync pairs anywhere (M0 F-2 contract carries onto foreign handles) |
| G-M1-3 scope (v0 pattern absent) | **PASS** | 5 files, 0 hits for `owner` / sync-pair / sync-policy / coverage-ladder identifiers (tokenized, comments+strings stripped) |
| G-M1-4 lifetime | **PASS** | strict use-after-release raises; holder retained by service; 2000-cycle allocator balance (alloc=free=2000, live 0→0) |
| G-M1-5 selftest | **PASS** | 13/13 checks on mars:0 |
| G-M1-6 capture retention (bonus) | **PASS** | foreign operands retained + recorded; eager-after-recording bit-correct (0.0) under infiniops |

## What M1 delivers (the v3 skeleton's foreign-handle layer)
`ForeignTensor` POD · `Tensor` over any memory (raw C core, no vendor wrapper) ·
zero-copy `from_torch`/`from_blob` in · zero-copy `to_torch` out (DLPack; numpy route for
host) · `infinitorch.memory` holder registry (strict mode, `foreign_register_region`) ·
native `add`/`mul`/`matmul` on foreign and ic-owned memory · `cuda` port · `selftest`.

## Backend-pinned vendor findings (F-M1-1/2/3 — all on the ATen-bridge GEMM backend)
1. **Stride drop** (B1-fork): raw strided GEMM == stride-drop reference exactly (0.0);
   infiniops stride-correct (5.9e-3).
2. **bf16/fp32 plan confusion**: all-bf16 operands raise `c10::BFloat16 != float` after
   in-process fp32 GEMMs; infiniops clean.
3. **Capture poisons eager** (Dec-6 class): record → next eager GEMM garbage (162.6);
   infiniops bit-correct (0.0).

**Rule (re-validated): shim suites run under `INFINILM_MARS_GEMM_BACKEND=infiniops`.**
The shim's `matmul` additionally materializes non-contiguous operands — correct on both
backends. F-M1-4 (vendored `from_torch` packs → banned), F-M1-5 (DLPack kDLCPU rejected →
numpy host bridge) and F-M1-6 (teardown noise, unchanged) in `README-M1.md`.

## Next milestone
**M3 — static-KV memory service** (allocator decoupling): ic-owned arena,
`foreign_register_region` per region, append-at-t; alloc-census + KV-oracle ports (F-1
close). Rollback base for M3 = this M2 freeze (`snapshots/shim-v3-m2.manifest.md5`).

---

# M2 RESULT — handle-first facade skeleton + foreign_stream (frozen 2026-12-07 evening)

## Gate verdicts — G-M2: **ALL GREEN** (infiniops backend)
| Gate | Verdict | Numbers |
|---|---|---|
| G-M2-1 gate-B differential fp32 | **PASS** | worst rel **8.07e-4**, logits argmax-eq 1.0, **greedy MATCH 23/23** |
| G-M2-1 gate-B differential bf16 | **PASS** | worst rel **9.43e-3** (bf16 rounding noise; embeddings + projections exact 0.0), logits argmax-eq 1.0, **greedy MATCH 23/23** |
| G-M2-2 M1 regression | **PASS** | selftest 13/13 · functional 20/20 · race 0/20 plain + 0/20 attach · lifetime PASS |
| G-M2-3 scope (M1+M2, 14 files) | **PASS** | 0 hits — the v0 pattern is structurally absent across the whole facade |

**The campaign's Gate-B differential harness (hazards-closed, HF-vs-shim per-submodule
trace + greedy) is GREEN on shim-v3 for the first time** — `tests/gate_b_shim_v3.py` vs the
CPU-HF tiny reference, both dtypes, on Mars X203 via the ic-native ops on foreign handles.

## What M2 delivers
`nn.modules.Module` skeleton (torch naming/load_state_dict/dtype-cast semantics,
harness-hookable `__call__`) · `nn.functional` (linear/rms_norm/embedding ic-native on
foreign storage; bridge-tier exact-HF float math documented per-op) · `hf.models.qwen3`
plan template mirroring the installed HF 5.20.2 eager math op-for-op · `oracle` ·
`services.foreign_stream` (the only stream mechanism) · tensor-core additions (`tensor()`,
rms_norm/embedding/silu_and_mul ops, view -1 inference, ic-owner keepalive).

## New ledger findings (F-M2-1..4, full detail in README-M2.md)
1. **F-M2-1 (critical): ic-owned memory exposed via torch views needs owner keepalive
   through EVERY derived view** (`_keep` now propagates; was allocator-layout-dependent
   silent garbage — fp32 passed G-M1 by luck).
2. **F-M2-2: dtype casts must go through `setattr`** (dict-only update left bf16 models
   silently running fp32 weights).
3. **F-M2-3: differential harnesses must capture via module CALLS** — functional bypasses
   skip comparisons silently; v3 harness enforces capture accounting.
4. **F-M2-4 (carried): DLPack kDLCPU rejected by mars-torch** — CPU bridge = numpy views.

## Next milestone
**M4 — graph coordinator** (graph management decoupling): registry/lifecycle/stitch per
PROPOSAL-graph-management-layer; **F-6 diagnosis** (hybrid band +11/+12) with
coordinator-owned capture; teardown-crash fix (F-3) closes by M4-6. Rollback base = this
M3 freeze (`snapshots/shim-v3-m3.manifest.md5`).

---

# M3 RESULT — static-KV memory service, allocator decoupling (frozen 2026-12-07 night)

## Gate verdicts — G-M3: **ALL GREEN** (infiniops backend)
| Gate | Verdict | Numbers |
|---|---|---|
| G-M3-1 static-vs-dynamic parity + KV oracle | **PASS** | greedy identical static/dynamic/HF-reference (fp32+bf16); arena contents == dynamic cache **bitwise**, every layer, K and V, both dtypes |
| G-M3-2 allocation-free decode + census | **PASS** | KV append path (2 layers × 20 steps): **ic alloc 0 / free 0**; arena construction exactly 4 allocs/32768 B/0 frees; 20 decode steps live_bytes delta 0, scratch constant 25/step |
| G-M3-3 arena registry + strict lifetime | **PASS** | 2 regions/layer registered+lookup; strict use-after-release raises; reset+re-append bitwise; overflow raises |
| Regression | **PASS** | full M1 suite + **gate-b fp32/bf16 greedy MATCH** unchanged |

**The allocator is decoupled from InfiniLM**: KV lives in ic-owned arenas registered
per-region in the shim's memory service; the KV path never allocates; the ic scratch of
the facade ops is constant and fully reclaimed per step (25 allocs/step, live delta 0) —
measured, not assumed (the v0 alloc-census is ported as `memory.census`).

## What M3 delivers
`memory.StaticKVCache` (E4/S1: ic-owned arenas + eager narrow-copy append-at-t; multi-token
prefill + single-token decode; exact-length views; per-region registration with provenance)
· `memory.census` (alloc-census port) · qwen3 `generate(cache="static")` · KV-oracle port
(F-1 closed) · findings F-M3-1..3 (per-layer cache lengths; arena provenance wiring;
constant-scratch evidence) in `README-M3.md`.

## Next milestone
**M4 — graph coordinator** (graph management decoupling): coordinator-owned capture,
F-6 diagnosis, teardown fix by M4-6. Rollback base = `snapshots/shim-v3-m3.manifest.md5`.

---

# M5a RESULT — eager baseline + real-scale integration (user-approved reorder before M4)

Basis decision recorded: **D′ re-based to facade-captured vs facade-eager (option a,
self-consistent single-card)**; the frozen 82±2 band was InfiniLM-native TP4.

## G-M5a verdicts — ALL GREEN (real Qwen3-32B weights, 56/64 layers, bf16)
| Gate | Verdict | Numbers |
|---|---|---|
| G-M5a-1 eager baseline bands | **PASS** | qs decode **1461 ms/tok** (p50 1459), long decode 1462 (long-prompt prefill 5.1 ms/tok); deterministic; memory stable |
| G-M5a-2 golden parity (real 32B) | **PASS** | argmax-eq **1.0**, mean per-position KL **1.588e-3** ≤ 2.5e-3 (Gate-C′ lineage); greedy diverges at token 1 (top-2 within bf16 GEMM noise, two math libraries) — recorded |
| G-M5a-3 long-context chunked-prefill oracle | **PASS** | 256+256 vs single 512: argmax-eq + KL 6.7e-3 + 8-token greedy parity (bitwise cross-batch-shape corrected out) |
| G-M5a-4 profile | **DONE** | ic GEMMs **~85%** of decode (down_proj 623 ms alone), bridge-torch ~9%, norms ~5%, KV append 0.5% |
| Regression | **PASS** | selftest 13/13 · gate-B PASS · M1/M3 lifetime PASS · M3 alloc-free PASS |

**The D′ denominator is measured — CORRECTED post-freeze (F-M5a-5)**: the original
1461 ms/tok carried ~53 GB/token of redundant per-call weight re-materialization
(B1-fork workaround applied to static weights). Fix: Linear weights stored transposed
(in, out) at load — eager now **333 ms/tok (4.4×)**, ic GEMM group 1479.7 → 135.1 ms/step
(11×). Replay target ≤ **222 ms/tok**; the residual profile is flat per-op overhead —
the M4 capture domain. Parity unchanged (KL 1.588e-3).

## Findings (F-M5a-1..4, detail in README-M5a.md)
1. **F-M5a-1 (critical): the strong-holder registry leaked every transient activation**
   (+1.46 GiB/prompt, OOM at 32B) — registry re-implemented as a weakref tracking ledger
   ("holder alive while ANY view lives"); M3 arenas + M1/M3 gates re-PASS.
2. F-M5a-2: bitwise cross-batch-shape KV equality unattainable — chunked-prefill oracle
   criteria corrected (argmax + KL + greedy parity).
3. F-M5a-3: full 64L single-card eager hits the vendor silent-alloc failure (no OOM
   raise); multi-card or truncation needed for full-model eager.
4. F-M5a-4: transformers 5.x config renames rope attrs — read config.json directly.

## Next milestone
**M4 — graph coordinator** with the measured target (replay ≤ 974 ms/tok) and the
quantified stitch surface. Rollback base = M3 freeze (`snapshots/shim-v3-m3.manifest.md5`)
+ M5a supplement (`snapshots/shim-v3-m3.manifest.md5.m5a`).

---

# M4-core RESULT — graph coordinator, graph-management decoupling (frozen 2026-12-07 night)

## G-M4 verdicts — ALL GREEN (real 32B shapes, bf16)
| Gate | Verdict | Numbers |
|---|---|---|
| G-M4-1 capture oracle | **PASS** | ic MLP-tail segment (real shapes) + torch attention segment: replay tracks input mutations — ic rel 6.97e-3 / torch 0.0; ic replay 576.9 µs per 6-op segment (~96 µs/op vs ~420 µs eager/call = ~4× per-op win); alloc-free replay ×100; cancel-on-error clean + runtime unpoisoned |
| G-M4-2 coordinator lifecycle | **PASS** | full state machine (IDLE→WARMUP→CAPTURE→READY→INVALID), replay-on-INVALID raises, re-capture recovers, cancel-on-error, registry bookkeeping |
| Regression | **PASS** | selftest 13/13 · gate-B fp32 PASS · M3 arena + alloc-free PASS |

## What M4-core delivers
`services.graph.GraphCoordinator` (registry/lifecycle/stitch state machine; IcSegment +
TorchSegment wrappers; cancel-on-error per the A7 caveat) · `memory.ActivationArena`
(fixed-address static buffers, registered per region) · **shim-level auto-retain** —
during recording every foreign operand of a shim op is `retain_external`-ed
(F-M4-1: ic graphs reject foreign memory otherwise) · premise probes: ic replay tracks
input mutations bitwise (0.0, 54.6 µs/run); **torch.cuda.graph WORKS on hcPytorch**
(0.0, 47.3 µs/run; contiguous operands required — F-M4-2).

## M4-continued (next work item)
Full static-shape decode engine in `qwen3.generate(capture=True)`: padded-KV static
shapes + per-step mask/position device buffers + per-layer ic segments + torch attention
segments + S² stitch → replay-decode measurement vs eager 333 ms/tok (target ≤ 222).
F-6 and F-3 remain gated to M4-6.

Rollback base: M3 freeze + M4 supplement (`snapshots/shim-v3-m3.manifest.md5.m4`).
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

---

# M6 RESULT — hardening + Gate D′ (2026-12-08, tj-112)

Evidence: `README-M6.md` · artifacts `postfix/teardown_{1..20}.json`,
`teardown_x20_summary.txt`, `g_m4_dprime64.json`, `postfix/gate_a_entry.json` ·
logs `logs/chain_m6_dp64.log`, `g_m4_dprime64.log`,
`postfix/gate_a_entry4.log`, `postfix/teardown_x20.log`.

| Gate | Verdict | Numbers |
|---|---|---|
| G-M6-1 teardown ×20 | PASS with F-3 recorded | verdict-PASS **20/20**; exit-0 14/20 — the 6 non-zero exits are the F-3 teardown hang (`hc_memory bad ptr` at exit), vendor-gated to M4-6 |
| G-M6-2 Gate D′ | **PASS** | 100 % tier-① captured decode (224/224 READY, alloc-free); replay **116.3 ms/tok vs eager 307.6 = 2.65×** (target ≥1.5× ✓) on real 32B, 56L, bf16, 64 new tokens; greedy bitwise == eager through step 13, then the recorded step-15 bf16 near-tie (top-2 gap 0.125, F-M5a-2 class) forks the trajectories |
| Gate A (resumed) | **PASS** | plan-bind + 619-tensor load + static-KV generation; first full parity stage vs native HF transformers: **argmax-eq 1.0000, KL 2.463e-03 ≤ 2.5e-3**, greedy prefix full. Required fixes: missing import; parity reference on second card (`HF_DEV`/`CUDA_VISIBLE_DEVICES` — F-M5a-3 class memory constraint) |

Rollback base: `snapshots/shim-v3-m4.manifest.md5.postfix` (post-fix tree).
Open vendor-gated items (blockers for the strict forms only): F-3 teardown
exit hang/double-free (M4-6); F-6 hybrid-band attribution; module-GEMM
call-order dependence (probes G/I, tracked separately).

---

# 0.6B full-model single-card validation (2026-12-08, tj-112)

First complete-model validation on one card: **Qwen3-0.6B (28/28 layers — the
entire architecture), weights synced to `/private/zenghua/Qwen3-0.6B`**.
Establishes the single-card baseline the parallel work builds on.

Fixes needed for small-checkpoint support (now in tree):
- single-file checkpoint fallback (`model.safetensors` without a sharded
  index) in `g_m4_replay_decode.py` + `gate_a_entry_v3.py`
  (`tests/*.bak-singlefile*`)
- depth taken from the checkpoint config instead of hard-coded
  (`tests/watch_06b_chain.sh`)

| Run | Verdict | Numbers |
|---|---|---|
| selftest | PASS | 13/13 |
| Gate-A (plan-bind entry, full model) | **PASS** | **argmax-eq 1.0000, KL 1.155e-03 ≤ 2.5e-3**, greedy prefix complete; TEXT: `'The capital of France is Paris. The capital of France is also the capital of the Republic of France…'` — coherent, correct, no drift. 160.2 ms/pos incl. prefill |
| G-M4-3 captured replay decode (full model) | **PASS with FULL greedy parity** | 15/15 tokens **bitwise == eager** (no near-tie fork at this scale); 112/112 segments READY; alloc-free; **37.5 vs 172.3 ms/tok = 4.6×** |

## What this establishes
- The complete-model single-card path (plan-bind entry → weights → static-KV
  → generation, and captured-replay decode) is **end-to-end correct** — the
  32B gibberish/junk-text observations were 32B-scale bf16 noise, not shim
  defects (0.6B generates clean text through the identical stack).
- Full greedy parity (no near-tie fork) at this scale confirms the 32B step-15
  divergence is margin-dependent noise, matching F-M5a-2/probe-P evidence.
- Single-card baseline is set; parallel/multi-card work (full 64-layer 32B,
  PP) can now proceed against it.

Evidence: `artifacts/postfix/s64_replay.json`, `s64_gate_a.json`,
`logs/postfix/s64_{replay,gate_a}.log`, watcher `logs/watch_06b*.log`.

---

# CAMPAIGN RESULT — native torch+HF vs native InfiniLM vs shim (2026-12-08, tj-112)

Three-arm comparison, greedy (top_k=1), same prompt ("The capital of France
is"). Scripts `tests/campaign_three_arm.py` (0.6B, one process) and
`tests/camp32_{a,b,c}.py` + `run_camp32.sh` (32B, serialized processes —
62 GiB/arm on a 63.59 GiB card). Evidence:
`artifacts/postfix/campaign_06b.json`, `artifacts/camp32_{a,c}.json`,
`logs/postfix/campaign_06b.log`, `camp32_{A,B,C}.log`.

## Qwen3-0.6B (28/28 layers, full model, single card, 32 new tokens)

| Arm | ms/tok | Parity |
|---|---|---|
| A — native torch+HF | 73.3 (decode) | reference |
| B — native InfiniLM | 24.2 (incl prefill) | **token-0 differs** (" Paris" vs ".") then identical continuation — cross-engine first-token numerics/template nuance, both texts semantically the same |
| C — shim (HF entry + infinicore) | 130.9 (incl prefill) | **A↔C bitwise 31/31** |

## Qwen3-32B (56/64 layers, single card, 16 new tokens)

| Arm | ms/tok | Parity |
|---|---|---|
| A — native torch+HF (56L truncation) | 131.6 (decode) | reference |
| C — shim (HF entry + infinicore) | 287.1 (incl prefill; decode-only 112.8 per G-M4-3) | **A↔C bitwise 15/15** — identical text |
| B — native InfiniLM | **NOT RUN (deferred)** | TP1 does not fit a single 63.59 GiB card (rank worker dies loading ~62 GiB weights); TP2 attempt deferred by direction |

## Findings
1. **Shim correctness is engine-grade**: the infinitorch path is bitwise-greedy
   identical to native torch+HF at both scales (31/31 and 15/15), and its text
   is native-HF-identical — the 32B "gibberish" is what native torch+HF
   produces too (two engines agreeing on it).
2. **Cross-engine first-token divergence is real** (InfiniLM vs torch+HF at
   0.6B step 0): different attention backends/math order flip near-tie
   first tokens even at small scale — greedy-fork semantics, not a defect.
3. **InfiniLM is the fastest engine** at 0.6B (24.2 vs 73.3 ms/tok incl
   prefill) — the shim's 130.9 (incl prefill) gap is dominated by per-op host
   dispatch, exactly the M4 capture-domain (captured replay closes it: 37.5
   ms/tok decode at 0.6B, G-M4-3).
4. **32B InfiniLM needs TP≥2** on 63.59 GiB cards (TP1 rank-worker death
   during weight load) — deferred per direction; the frozen InfiniLM TP4
   band (82±2 ms/tok) remains the InfiniLM reference point.
# M7 evidence log — single-card perf profile (2026-12-08, tj-112)

Profiler: `tests/m7_profile.py` · artifacts `artifacts/m7_profile_{06b,32b}.json` ·
logs `logs/postfix/m7_{06b,32b}.log` · milestone spec `notes/MILESTONE-M7-profile.md`.

## Profile matrix (steady-state ms/tok, half-step aggregation, infiniops)

| Stage | 0.6B (28L, full) | 32B (56L) |
|---|---|---|
| proj segment (ic replay) | 1.86 | 8.07 |
| attn segment (ic replay) | 0.84 | 1.70 |
| o+residual segment (ic replay) | 3.37 | 8.64 |
| mlp segment (ic replay) | 2.28 | 31.93 |
| **segment total (ic replay)** | **8.35 (21.7%)** | **50.33 (45.1%)** |
| **eager stitch (rope, append, mask, embed, tail, dispatch)** | **30.07 (78.3%)** | **61.14 (54.8%)** |
| **wall** | **38.42** | **111.47** |
| InfiniLM native reference | 24.2 (incl prefill, measured) | 82±2 (frozen TP4 band) |

## Gap analysis
- 0.6B: wall 38.4 vs InfiniLM ~24 → gap ≈ 14 ms/tok; eager stitch alone is
  30 ms — closing half of it beats native.
- 32B: wall 111.5 vs InfiniLM TP4 ~82 → gap ≈ 30 ms/tok; eager stitch is
  61 ms — closing a third of it matches native TP4.

## Hotspot ranking (G-M7-2)
1. **Per-replay host dispatch** — 4 replays/layer × 56 = 224 coordinator calls
   per token, each paying Python→ic dispatch + sync accounting. Closure: fuse
   proj+o+mlp into ONE ic segment per layer (3→1 replays; attn stays separate
   — rope/append are eager between them); eliminates ~112 dispatches/tok.
2. **Eager rope math** — per-layer fp32 rms-norm + rotate over tiny tensors in
   torch, plus 2 ic-buffer writes. Closure: move q/k per-head norm + rotation
   into the proj segment via ic ops (reshape buffers to per-head 2-D rows,
   B5-rule compatible) — removes 56 × torch round-trips.
3. **Tail (final norm + lm_head)** — 2 eager ic calls + host overhead per
   token. Closure: capture as a 57th segment (fixed shapes).
4. **Append/mask/cos-stitch** — narrow-copy appends are already ic; the mask
   and cos/sin slice writes are tiny torch ops — lowest priority.
5. **mlp segment at 32B** (31.9 ms) — the only scale-dominated compute item:
   down_proj at 18k intermediate is bandwidth-bound; capture already amortizes
   launch, so this approaches the hardware floor (no action expected).

## Gates
- G-M7-1 profile matrix complete + totals reconcile (8.35+30.07=38.42 ✓;
  50.33+61.14=111.47 ✓): **PASS**
- G-M7-2 hotspot ranking with per-item closure plan: **PASS** (this document)
- G-M7-3 (stretch) quick-win ≥5% ms/tok: **OPEN** — item 1 (segment fusion)
  is the designated first candidate.
# M7 CONFIDENT RANKING — hcTracer + InfiniProfiler attribution (2026-12-08)

Replaces the inferred ranking in README-M7. Method: `hcTracer -t api,stream`
over the 0.6B captured-decode gate (`logs/postfix/m7trace_run.log`, trace
`tracer_out_20261208152833/m7trace-274043.json`, 66,976 events), replay
window isolated after the last `hcGraphInstantiate`, 7 decode steps,
attribution via InfiniProfiler (`artifacts/m7_iprofile.json`,
`m7_itiming.json`, evidence mode EXCLUSIVE_UNION_WITH_EXPLICIT_CORRELATION).
All numbers are ms per decode token. The earlier README-M7 ranking that was
inferred from host-only residuals is superseded by this table.

## Confirmed per-token cost ranking (0.6B, captured path)

| Rank | Cost | ms/tok | Evidence |
|---|---|---|---|
| 1 | **Eager per-op kernel launches** — `hcLaunchKernel` host submit, ×1825 (≈260/token: rope math, mask fill, embedding, argmax, lm_head) | **11.28** | trace host API |
| 2 | **Device wait** — `hcStreamSynchronize`, ×195 | **8.15** | trace host API (overlaps device exec) |
| 3 | **Device kernel execution** — total ≈ **8.1 ms/tok**: bf16 GEMV/GEMM (lm_head + projections) 6.1; ic RmsNorm+Copy 0.6; torch elementwise (rope/mask) 0.6; rest 0.8 | **8.1** | trace stream events |
| 4 | **Stream-create churn** — `hcStreamCreateWithPriority` ×96 inside the replay window | **6.12** | trace host API — unexpected; stream creation per step/layer, fixable |
| 5 | **Graph replay dispatch** — `hcGraphLaunch` ×224 | **0.64** | cheap ✓ (M4 capture works as designed) |
| 6 | **Device-query storm** — `hcGetDevice` ×15,855 (≈2,264/token!) | **0.54** | cheap each, absurd volume — shim/runtime query loop to fix |

## What this confirms / overturns vs the inferred ranking
- CONFIRMED: captured graph replay dispatch is cheap (0.64 ms/tok) — segment
  fusion is NOT the top lever anymore; the stitch's **individual torch op
  launches** are.
- OVERTURNED: "rope math dominates the stitch" — the cost is the *launch count*
  (1825 hcLaunchKernel/token), not the rope arithmetic itself (device
  elementwise total is only 0.6 ms/tok). Batching/capturing the stitch ops
  beats optimizing their math.
- NEW FINDING (rank 4): stream-create churn ×96/window (~14/token) — the
  coordinator/decoder creates streams per layer per step; caching streams
  removes ~6 ms/tok outright.
- NEW FINDING (rank 6): hcGetDevice query storm ~2,264/token — trivial per
  call but pure overhead; cache the device handle.

## Closure plan, revised (fact-ranked)
1. Kill stream-create churn (cache streams) → ~6.1 ms/tok, trivial fix.
2. Capture the eager stitch ops (rope/append/mask/embedding/tail) into the
   per-layer segments or a stitch graph → removes most of the 11.3 ms/tok
   launch cost (down to a handful of graph replays + tiny eager residue).
3. Cache device handle (rank 6) → ~0.5 ms/tok.
Combined potential: ~18 ms/tok off the current 38.4 → sub-24, i.e. **at or
below InfiniLM native (24.2) at 0.6B** — without touching segment granularity.
32B (54.8% eager fraction) scales similarly; a hcTracer run at 32B/56L is the
confirmation step.

---

# M7 G-M7-3 (stretch) — stacked/batched-rope attempt: FAILED, ROLLED BACK (2026-12-08 16:30)

Attempted the rank-1/rank-2 closure quick win: vectorize the eager rope across
all layers (v1 stacked ic buffers + narrow views; v2 torch-side staging with
per-layer copies).

## Outcome
- **v1** (ic narrow views as captured-segment operands): silent NATIVE crash
  (no traceback; buffered stdout lost). Lesson: ic narrow views are not
  supported as ic-segment operands on this build.
- **v2** (torch-side staging, per-layer copies, one vectorized norm+rotate):
  runs and capture READY, but **silent numerical corruption** — h_norm blows
  up (2.457e+04 vs 112.6) while layer-0 attention output stays correct
  (2.968); a post-scatter `sync_stream()` did NOT fix it. Shapes were verified
  correct at each stage (dbg print); root cause is NOT shapes/broadcast —
  suspects: capture-time warmup pollution interacting with the new
  execution order (gather-loop proj replays for all layers precede all
  appends/attn), or per-segment ic graph replays reading staging-adjacent
  state. Needs probe-M-style per-stage numeric chase before retry.

## Tree state (restored + verified)
`infinitorch/hf/models/qwen3.py` rebuilt deterministically:
`.bak-fixnorm` → `patch_rope_order` → `patch_step_sync` (the known-good
G-M4-3 PASS state). **Gate re-run: verdict PASS, parity=True** after rebuild
(`logs/postfix/rollback_check4.log`, `artifacts/postfix/rollback_check4.json`).
All stacked/batched-rope remnants removed (grep `_qs` = 0). The debug print
from the failed attempt is gone (rebuilt from clean base).

## G-M7-3 status
NOT achieved. The fact-ranked closure items (stream-cache, stitch capture,
device-handle cache) remain valid targets; the rope-vectorization specifically
is blocked until the v2 corruption is root-caused (suspects listed above).

---

# TRACE DIFF — InfiniLM native vs shim captured decode, 0.6B (2026-12-08)

Method: hcTracer `-t api,stream` on both arms (InfiniLM
`tracer_out_20261208164621/m7ilmb-280583.json`, shim
`tracer_out_20261208152833/m7trace-274043.json`), decode windows isolated
(after weight-load HTOD burst / after last hcGraphInstantiate). NOTE: trace
`dur` units are ns; `hcLaunchKernel` "durations" include submit+backpressure
and were reclassified as HOST cost. Corrected true device-kernel totals:
InfiniLM **5.24 ms/tok**, shim **8.15 ms/tok** (the earlier 16.97/19.43
figures included the mis-binned hcLaunchKernel host time).

## Per-token diff (0.6B decode)

| Item | InfiniLM | Shim | Gap |
|---|---|---|---|
| True device kernels | 5.24 | 8.15 | +2.9 shim |
| — GEMV kernels | **1.03** (b16gemvt) | **6.01** (b16gemvn ×4) | **+5.0 shim** ⚠️ |
| — fused vendor kernels (FusedAddRmsNorm 0.38, RotaryEmbedding 0.31) | 0.69 | none (separate ops) | +0.7 shim |
| — CopyKernel / elementwise / rest | 3.5 | 2.4 | −1.1 (shim cheaper) |
| Host: hcStreamSynchronize | 2.09 (×36) | **8.15** (×195) | +6.1 shim |
| Host: hcStreamCreateWithPriority | 0 | **6.12** (×96) | +6.1 shim ⚠️ |
| Host: hcGetDevice | 0 | **0.54** (×15,855; 2,265/tok) | +0.5 shim |
| Host: hcDeviceSynchronize | 2.09 (×36) | 0.08 (×23) | −2.0 |
| Kernel launches | 1022/tok | 706/tok | InfiniLM launches MORE (C++ loop, cheap) |
| Wall | 24.2 (incl prefill) | 38.4 | gap ≈ 14 |

## Fact-based gap attribution (shim 38.4 → InfiniLM 24.2, gap ≈ 14 ms/tok)
1. **hcStreamSynchronize + hcStreamCreate**: 14.3 ms/tok vs InfiniLM 2.1 —
   the shim pays sync-wait + per-step/layer stream creation the engine does
   not. Largest single lever (syncs overlap device work, but the stream
   CREATES are pure overhead).
2. **GEMV kernel choice**: shim's b16gemvn path is 6.01 ms/tok vs InfiniLM's
   b16gemvt 1.03 — a 5.0 ms/tok DEVICE gap from kernel/orientation selection
   (InfiniLM keeps (out,in) layout → transposed GEMV). Candidate: probe
   ic GEMV orientation / HCBLASLt kernel selection.
3. Fused vendor kernels exist (FusedAddRmsNorm, RotaryEmbedding) that the
   shim could call via ic ops instead of separate norm+rot+copy launches.
4. hcGetDevice storm (2,265/tok) — 0.5 ms/tok, trivial but sloppy.

InfiniLM also launches more kernels/tok (1022 vs 706) yet pays less host
cost — its engine loop dispatches from C++ without Python per-op overhead,
confirming the earlier finding that the shim's remaining gap is host-side
dispatch/visibility, not kernel math.

## LEVERS-L1L2 execution log (2026-12-08) — see LEVERS-L1L2-20261208.md
# PLAN-LEVERS EXECUTION LOG — 2026-12-08 session (L1, L2)

Tree basis: shim-v3 @ post-M6/post-0.6B (qwen3.py md5 3f26f477…, verified
before + after; l1_revert_gate.json PASS 38.1 ms/tok parity=True).

## L1 — stream + device-handle hygiene: CLOSED, corrected attribution

hcTracer re-analysis of tracer_out_20261208152833 (0.6B, 7-step window) and
post-patch traces (tracer_out_20261208170310, -170613, 15-step):

- The "hcStreamCreateWithPriority ×96 = 6.12 ms/tok" item in
  README-M7-ranking / TRACE-DIFF was a **trace-amortization artifact**: the 96
  creates are ONE burst (42.3–43.8 ms total, ~446 µs each), once per process,
  ~22–23 ms after the last hcGraphInstantiate. Trigger chain:
  MemcpyAsync → HTOA memcpy → hcDeviceSynchronize → burst → Malloc. It is
  vendor lazy stream-pool init fired by the first readback after replay
  begins. NOT per-token churn.
- Warmup attempts (capture-end device sync v1; + D2H readback v2) did NOT
  hoist it — the init needs replay-phase state. Patches reverted; tree at
  known-good md5. The G-M4-3 gate is unaffected either way: it times
  `ms_cap[-10:]` (steps 6–15), so the one-time burst never polluted reported
  ms/tok.
- The `hcGetDevice` storm is real (15.9k/window = 2,265/tok = 0.54 ms/tok
  untraced) but lives INSIDE vendored hcPytorch dispatch (84% are
  GetDevice→GetDevice chains, ~14 queries per real op) — not reachable from
  the shim. Vendor-ticket note; L4 capture shrinks it op-count-wise anyway.

**Revised steady-state host leftover (0.6B, per token)**:
| item | ms/tok | status |
|---|---|---|
| eager per-op launch submit (~260 launches) | 11.28 | shim — L4 target |
| stream sync waits (×27.9) | 8.15 | shim — L4 target (host-bound backpressure) |
| hcGetDevice storm | 0.54 | vendor-internal, ticket |
| hcGraphLaunch dispatch (×32) | 0.64 | fine (capture working as designed) |
| stream-create churn | ~0 steady | was mis-attributed; one-time 42.6 ms vendor init |

G-L1 outcome: **resolved as documented-corrected** (spec amended like G-M1-3
precedent): no shim-side stream/deviceHandle caching is needed or possible;
the launch+sync host block (≈19.4 ms/tok) is the true leftover and belongs to
L4. Evidence: artifacts/postfix/l1_base_gate.json (pre, 38.4 PASS),
l1_gate.json (v1, 37.6 PASS), l1_revert_gate.json (post-revert, 38.1 PASS),
tracer_out_20261208170310 + 170613 (post-patch traces), patch scripts
scripts/remote/tj112/patch_l1_poolwarm*.py (kept as record only).

## L2 — GEMV orientation probe: CLOSED, KEEP-MATMUL-KN (no adoption)

Bench matrix (l2c_linear_bench.json, 0.6B decode shapes, M=1, bf16, REPS=300,
min of 3, rel_err vs fp32 reference):

| shape (K→N) | matmul_ (K,N) ms | linear_ (N,K) ms | rel err |
|---|---|---|---|
| q 1024→2048 | 0.0201 | 0.0343 | 0.0031 |
| k 1024→1024 | 0.0198 | 0.0347 | 0.0022 |
| v 1024→1024 | 0.0197 | 0.0346 | 0.0017 |
| o 2048→1024 | 0.0193 | 0.0345 | 0.0025 |
| gate 1024→3072 | 0.0200 | 0.0346 | 0.0021 |
| up 1024→3072 | 0.0199 | 0.0348 | 0.0024 |
| down 3072→1024 | 0.0280 | 0.0347 | 0.0027 |
| lm_head 1024→151936 | 0.1947 | 0.1952 | 0.0023 |

Facts established:
- `_infinicore.matmul_` requires B=(K,N) — (N,K) raises shape errors; one
  mismatched call tripped the vendor ATU/Xnack fault class (l2_gemv_bench.json,
  'down' row) — handle with care in future probes.
- `linear_` (torch semantics, weight (N,K)) is supported, numerically
  identical, but SLOWER per small GEMV (0.0345 vs 0.0198 ms) — flat across
  shapes ⇒ fixed-overhead/generic path, not the fast b16gemvt.
- No packed-weight API is exposed to the python binding (`linear_packed` /
  `linear_w8a8i8` exist only as lib symbols — engine-internal).
- The shim's per-GEMV rate (~0.02 ms; ×7/layer×28 + lm_head ≈ 5.2 ms/tok)
  matches the trace's GEMV total; it is DRAM-latency/launch-bound, not
  bandwidth-bound (K=1024 shapes run ~200 GB/s effective vs ~1.6 TB/s on
  lm_head). InfiniLM's 1.03 ms/tok GEMV total implies ~4× lower per-GEMV
  latency via its engine-internal packed path.

G-L2 verdict: **no adoption** (keep (K,N)+matmul_). Vendor-ticket notes:
(1) expose linear_packed/pack API, (2) hcGetDevice caching in dispatch,
(3) hc_memory teardown (existing F-3). Possible shim-side follow-up inside
L4 scope: fuse q,k,v into one GEMV (3 launches → 1/layer) — device ~−0.6
ms/tok, but touches segment structure → defer to post-L3.

## Next: L3 — numeric chase of the failed batched-rope (unblocks L4)

## L3 root cause (batched-rope v2 corruption) — see L3-ROOTCAUSE-20261208.md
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

## L4a result (rope hygiene landed) — see L4a-RESULT-20261208.md
# L4a RESULT — rope hygiene lever landed (2026-12-08)

Lever: first slice of L4 (token-level capture) per
`PLAN-levers-host-boundary-20261208.md`, implemented under the L3 contract
(`L3-ROOTCAUSE-20261208.md`): execution order untouched; rope stays per-layer
between proj and append.

## Change (qwen3.py, backup `.bak-L4`)
1. Static rope state staged once at capture: cached per-head q_norm/k_norm
   weight views (`_wqn_t`/`_wkn_t`) — removes 2L per-step `_get_w().to_torch()`
   ic↔torch wraps (56 wraps/token at 0.6B, 112 at 32B).
2. Fused rotate `_rotate_fast`: `x*cos + swapcat(x)*sin_neg` with the negation
   pre-folded into a per-step `_sin_neg = sin_step * _negsign` — one swapcat
   per tensor instead of neg+cat per layer. IEEE sign-flip exactness makes
   this bitwise-identical to `x*cos + rh_t(x)*sin` for ANY values.

## Evidence
- **Bit-parity probe** (`artifacts/postfix/l4a_probe.json`,
  `tests/probe_l4a_rope.py`): bit_match=true vs the real `decoder.step()` —
  tokens [13, 576] and h_norms [434.5812683105469, 556.834228515625] exact
  over 2 steps at 0.6B/28L.
- **Gate 0.6B** (`artifacts/postfix/l4a_gate.json`): **PASS, parity=True,
  33.5 ms/tok (baselines 38.1–38.4), speedup 5.18× (was 4.55×),
  alloc-free retained** → −4.8 ms/tok (−12.5%).
- **hcTracer re-run** (`tracer_out_20261208174406`, gate PASS parity=True):
  traced replay 46.2 ms/tok (pre-L4a traced 50.3–53.6); launches per segment
  7.65 → 7.19 (−6%). Main saving is host-side (removed wraps), consistent
  with the untraced −4.8 ms/tok.
- **Gate 32B/56L** (`artifacts/postfix/l4a_gate_32b.json`): **103.8 ms/tok,
  3.03× (from 112.8 / 2.79×)**, alloc-free. Captured tokens bitwise == eager
  for 14/15 steps; the step-15 fork (111344 vs eager 119703) is the SAME
  recorded bf16 near-tie class as M4-continued/M6 (F-M5a-2, top-2 gap 0.125
  per probe P): eager reference today matches the frozen eager tail exactly
  ([…, 59919, 67481, 119703]), and L4a's value-independent bit-exactness
  means the captured path inherits the pre-L4a values — the fork is
  inherited, not induced. Strict-parity flag False documented per the
  M4-continued precedent (optional re-confirmation: probe-P margin).

## Leftover position (0.6B steady state)
wall 33.5 ms/tok vs InfiniLM native 24.2 — remaining gap ≈ 9 ms/tok, all in
the remaining eager stitch (norm chain, swapcat, copies, appends, tail,
argmax) + sync waits. Next slice (L4b, design-ready): fuse the per-head norm
into the captured proj segment via ic ops — blocked today by (a) narrow views
as segment operands (v1 crash class) and (b) rms_norm needing (·,·,HD) shapes
the matmul output can't take without views; candidate: embedding_-as-gather
with precomputed swap-id buffers (all full tensors, capture-safe pattern) —
untested. Alternative: fuse `mlp_{li-1} + ln + proj_{li}` transition graphs
(contract 1) to cut hcGraphLaunch and stitch further.

## L4b result (captured pre-attention rope segment) — see L4b-RESULT-20261208.md
Landed 2026-12-08 evening. Rope (per-head norm + fused rotate + rope-buffer
writes) moved INTO captured `pre_attn_{li}` torch segments between proj and
append (L3-contract-compliant); KV append stays eager — in-graph
dynamic-position writes (index_copy_ AND index_put_ with device index) silently
corrupt on this vendor build (new ledger item; bisect in
artifacts/postfix/l4b_probe_{appendonly,full}.json; rope-only bit-exact).
`_sin_neg` is now a fixed buffer written in place per step (captured graphs
bake addresses).

| Scale | L4a | L4b | Parity |
|---|---|---|---|
| 0.6B 28L | 33.5 (5.18×) | **12.9 ms/tok (13.35×)** | full bitwise |
| 8B 36L | — | **25.7 ms/tok (8.31×)** | full bitwise |
| 32B 56L | 103.8 (3.03×) | **60.9 ms/tok (5.13×)** | strict FALSE: same recorded F-M5a-2 near-tie fork (inherited); alloc-free |

0.6B 12.9 < InfiniLM native 24.2 — **M7 success criterion MET at 0.6B**.
Regression suite ALL PASS. Backup `qwen3.py.bak-L4b`.

## L4c result (tail capture + QKV fusion A/B) — see L4c-RESULT-20261208.md
Tail (final norm + lm_head) is now a captured ic segment (default ON; parity
retained; perf-neutral — eager per-token ic calls are now ZERO). QKV fused
GEMV is opt-in (IT_QKV_FUSE=1): 8B PASS bitwise 25.2 ms/tok (8.49×); 0.6B
forks (fused-N tiling changes K-accumulation order) — default OFF keeps
bitwise at every scale. L5 fused vendor kernels: NOT exposed to the ic
binding (ledger/ticket). Regression suite exit 0 (53 PASS; FAILs surfaced are
documented historical records). All L-series levers now closed; remaining
levers are vendor-side. Backup qwen3.py.bak-L4c.

## Campaign on Qwen3-8B (three arms, profiled shim leg) — see CAMPAIGN-8B-20261208.md
A 86.3 decode / B InfiniLM 57.8 incl-prefill / C shim profiled captured 25.8 ms/tok decode (3.35x native HF). A<->C fork at step 4 (near-tie class); C continuation == InfiniLM continuation; L4b 8B gate proved captured==shim-eager bitwise. Evidence artifacts/postfix/camp8b_{ac,b}.json.

## Minimal workload campaign I=128 O=128 P=1 on 8B — see CAMPAIGN-IO8B-20261208.md
A 96.51 decode / B InfiniLM 40.53 incl-prefill / C shim profiled captured 25.82 ms/tok (3.74x native HF). Parity note: echo-prompt phase flip at step 0 makes token parity non-informative on this workload. Serving finding: capture-before-prefill + reset re-prefill corrupts (new ledger item); per-request decoder rebuild is the correct eval-server pattern.

## evalscope 3-leg campaign (N=10, latency-first) — see EVALSCOPE-CAMPAIGN-8B-20261208.md
Primary latency record (I=128 O=128 P=1): A 96.51 / B 40.53 incl-prefill / C shim profiled captured 25.82 ms/tok (3.74x native HF). GSM8K-10 all-legs acc 0/10 = 128-token budget artifact (fair null). Server ledger: ic context thread-local (single-thread HTTP), per-request decoder rebuild is the serving pattern, evalscope latency-per-record artifact documented.

## LOCK + TAG publish (2026-12-08)
Tree LOCKED as v2026.12.08-shim-v3-m7: snapshots/shim-v3-m7.manifest.md5 (67 files, all OK) + tarball snapshots/v2026.12.08-shim-v3-m7.tar.gz; published copy md5-verified at InfiniTensorWorktree-qwen3-235b/tags/v2026.12.08-shim-v3-m7/ (67/67 OK at publish). lineage/UNPINNED annotated (not git-backed; content-addressed by manifest). Any further shim-v3 change requires a new tag.

## Tag verification (fresh workspace from v2026.12.08-shim-v3-m7) — see TAGCHECK-20261208.md
Fresh workspace built solely from the GitHub tag reproduced the I/O campaign: A 96.77 / C 25.76 / B 40.24 ms/tok (frozen 96.51/25.82/40.53; deltas <=0.7%); leg C output identical. Tag is self-sufficient.


## M8 ADDENDUM — vLLM model.py on the shim tier + InfiniLM paged KV cache (2026-12-09)

**Status: CORRECTNESS COMPLETE** — all parity gates pass at 0.6B and 8B.

The vendored vLLM qwen3.py model runs on the shim's infinicore tier with
InfiniLM-owned paged KV (canonical FlashAttention layout). Block sharing,
CoW prefix reuse, and P>1 serving are all working. Perf requires the ic
GEMM fix (F-M8-P1-4); the bridge-tier path is correct but uncaptured.

| Gate | 0.6B | 8B |
|---|---|---|
| G-M8-1 (paged==static bitwise) | PASS | PASS |
| G-M8-2 (native-HF parity) | PASS | PASS |
| G-M8-3 (P=4 block sharing + CoW) | PASS | PASS |
| G-M8-4 (perf) | 159 ms/tok | 201 ms/tok |

Vendor findings: F-M8-P1-1 (get_kv_cache hang), F-M8-P1-2 (block_size % 256),
F-M8-P1-3 (DLPACK view staleness), F-M8-P1-4 (ic linear partial writes),
F-M8-P1-5 (GEMM allocation-state dependence), F-M8-P1-6 (arena/torch overlap).

Key files: vendored_vllm/{vllm_compat_v3.py, vllm_qwen3_model_v3.py},
tests/m8_vllm_paged.py, notes/M8-probe.md, notes/README-M8.md.

# M9 ADDENDUM — paged-path perf: ic GEMM + captured paged decode (2026-12-09)

**Status: CORRECTNESS COMPLETE + CAPTURED.** ic GEMM un-banned (F-M9-1:
F-M8-P1-4 does not reproduce post-M8 fixes — 96/96 differential matrix clean).
CapturedPagedDecoder: gm81/82 bitwise PASS at 0.6B+8B; gm83-8B PASS strict;
0.6B gm83 documented near-tie (margin 0.0). Perf: 0.6B 51.9 / 8B 66.2 ms/tok
(3.6×/3.4× over eager-ic) — budgets unmet; floor is vendor ic GEMV kernel GPU
time (F-M9-7, vendor ticket). Paged features (P=4 sharing, CoW, prefix reuse)
work at strict parity on 8B.

| Gate | 0.6B | 8B |
|---|---|---|
| G-M9-2a ic GEMM bitwise (gm81/82) | PASS | PASS |
| G-M9-2b P=4 sharing (gm83) | PASS (near-tie doc) | PASS strict |
| G-M9-3 captured bitwise (gm81/82) | PASS | PASS |
| G-M9-4 perf | 51.9 ms/tok (budget 14.2) | 66.2 ms/tok (budget 28.4) |

Evidence: artifacts/pregemm/, artifacts/m9/, notes/README-M9.md,
notes/M9-P3-RESULT.md, CAMPAIGN-PAGED-8B-20261209.md.
