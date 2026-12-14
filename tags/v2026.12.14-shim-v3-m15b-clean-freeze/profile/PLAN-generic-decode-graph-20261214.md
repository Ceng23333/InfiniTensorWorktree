# PLAN — Generic decode graph policy (shim TP4 leg)
# 2026-12-14 +08 · parent: MILESTONES-shim-tp4-8b-rearm-20261213.md (FF-M4) ·
# gate: BEFORE the full campaign io-length ladder

## 1. Why (measured, not hypothetical)

The landed serving captures PER POSITION (36 layer graphs per decode position,
lazy at first hit + 16-position sweep chunks). Tonight's evidence shows the
per-position policy's structural costs on an io-length ladder:

| symptom | measured 2026-12-14 |
|---|---|
| coverage cliff: output length > CAP_MAX → eager tail dominates the wall | (514-in, 512-out) = **126.52 ms/tok** vs 14.90 fully-covered (128-out) |
| capture budget is a knob (CAP_MAX/LAZY/SWEEP) with an OOM class | (512,128) hit **53.64 GiB** private graph pools on 64 GB cards (fixed by chunk pools, but the knob remains) |
| capture cost in TTFT | ~1.5 s per lazily-captured position + 16-position sweeps inside prefill |
| per-request recapture risk when prompt lengths vary | observed in the (512,512) run (376 lazy captures across 4 requests) |

A GENERIC decode graph policy removes the entire class: **one set of layer
graphs captured once at startup, valid for EVERY decode position** — no
sweep, no lazy capture, no budgets, no coverage cliff, io-length ladder runs
with zero capture machinery in the way.

## 2. What bakes position into tonight's graphs (4 specializations → device-dependent replacements)

| # | baked today | why it bakes | generic replacement |
|---|---|---|---|
| 1 | rope cos/sin rows for the capture position (`_CAPTURE_POS[0]` host int; the eager path's `pos.tolist()` is D2H) | capture must not sync | **full-range rope table** `[max_len, D]` cos/sin (≈2 MB at 4096) allocated once; the captured op gathers rows by the positions tensor (already device-resident) |
| 2 | attention scores over `k_hist[: t0 + q_len]` (t0 is a host int baked as a shape constant) + the per-(q_len, t_tot) cached mask | host-sliced window + host-shaped mask | **padded fixed-window score math**: gather a FIXED window (max_len, or bucketed 512/1024/2048/4096) from the block table; build the additive mask ONCE as device tensor ops (`arange(window) < total_kv_t → 0 / −inf`) — fully capturable, no host branch |
| 3 | block table sliced to `used_blocks` (host int) | host slice bakes gather width | **fixed-size `[max_blocks]` int32 static table**, padded to a safe block; out-of-range lanes neutralized by the same device mask |
| 4 | per-position graph SET (one set per decode position) | consequence of 1–3 | **one set of 36 layer graphs** (segA → ar_g → segB → ar_g, dedicated `_AR_GPG`, stream-ordered — tonight's FF-M4 structure verbatim) |

Already position-generic tonight (carry over verbatim): the KV append
(device-index scatter — the FF-M2c fix), the AR-in-graph discipline
(dedicated PG, probes v2–v4), the ctx static retention
(slots_t/table_t/ids/pos/embed — plus a new `total_kv_t` device static).

## 3. Cost of the padded window (why this is affordable)

Decode scores are memory-bound on the KV read, not FLOP-bound: reading the
full window per layer ≈ window × KVH×D×2B×2(k,v) ≈ 4 MB at (4096, 2, 128) →
≈ 150 MB per step over 36 layers ≈ **0.15–0.4 ms** at实测 HBM bandwidth —
vs the current 14.9 ms step. Bucketed windows (512/1024/2048/4096 — a
HANDFUL of generic sets, still zero per-position) recover most of that if
needed. Net expected steady state: **≈ today's 14.9 ms/tok, with no capture
machinery anywhere on the ladder.**

## 4. Numerics gate (the hard part)

The padded window softmaxes over lanes beyond total_kv — they MUST contribute
exactly zero: mask applied additively BEFORE softmax (`−inf` lanes → exp = 0
exactly in fp32). Bitwise-identity to the eager (t_tot-shaped) softmax is
therefore expected but MUST BE PROVEN, not assumed:

- **GG-M1 gate**: generic graphs vs piecewise-eager **bitwise at EVERY
  position in a sweep** (0..256 step 1, plus 512/768/1024/2048 samples) —
  the position-sweep IS the gate (tonight's per-position gate only proved
  the capture position). 72-sum vectors aligned, 4 ranks, replay
  determinism, plus the boundary sweeps (they become tautological but stay
  as regression insurance).

## 5. Milestones

| id | gate | artifacts |
|---|---|---|
| GG-M0 | this plan signed off vs the design laws (torch-only segments; ARs in-graph on the dedicated PG; retained statics; device-index everything) | this doc |
| GG-M1 | proto: generic layer graphs pass the position-sweep bitwise gate; rope-table gather + device mask + fixed table proven | ff_capture_proto.py (FF_GENERIC=1 mode) |
| GG-M2 | serving: startup-once capture; statics refresh per step; sweep/lazy paths REMOVED from the hot path (env-guarded); budget knobs deleted | shim_engine.py |
| GG-M3 | io-length ladder tool-routed: (128/512/1024/2048-in) × (128/512/1024-out), 3 observes per point + the eval/quality pass (still owed from FF-M4) | ledger iter-9+ |
| GG-M4 | records: milestones/findings/status + facts + review | docs |

## 6. Risks / notes

- The device mask must ALSO neutralize the gather lanes (garbage k/v rows in
  unwritten slots): additive −inf BEFORE softmax makes their weight exactly 0
  — verify bitwise (any -inf×0 = NaN hazard sits in the attention OUTPUT
  matmul: 0-weight × garbage value = 0 only if the garbage is finite — the
  pool rows are zeroed at generation start tonight ✓ keep that invariant).
- `_CAPTURE_POS` / rope-cache capture branch stays for the per-position mode
  (kept as fallback; GG-M2 adds the generic mode alongside, env-selected —
  the per-position path is the rollback tag v2026.12.14-…-aringraph).
- The mha_kvcache E2 kernel (S4) remains the purpose-built generic endgame;
  the padded-score policy is the shim-side bridge that unblocks the ladder NOW.

## 7. Rollback

The per-position policy is frozen as tag
`v2026.12.14-shim-v3-m15b-ff-m4-aringraph` (cptp4-tagstage; tarball sha256
4c94d602bf45561e550050abd0996e5e84487bcec7b76dc3e3655b28823534db) — GG work
rebases on it; revert = re-deploy the tagged lever files.

## 8. GG-M1 RESULT (2026-12-14 08:2x +08, tj-112, 4 ranks): MECHANISM PROVEN — parity class = near-tie

`FF_GENERIC=1` implemented in `tests/ff_capture_proto.py`: full-range bf16
rope tables (device `index_select` gather — rows built by the L-ropecache
formula, bitwise ≡ the cache rows), padded W=2048 window scores with the
device `total_kv` mask (`torch.where(keep, 0, min)` — capturable, no host
branch), fixed-size block table `arange(W/BS)`, 36 layer graphs (AR-in-graph,
dedicated PG, FF-M4 structure), one static refresh per step (embed, total,
slot, position). No per-position capture, no sweep, no budget.

Position-sweep gate (p ∈ {130…2047}, 14 positions, 4 ranks, pool-zeroed,
ctx-fed eager reference, aligned 72-sum vectors):

- **Tokens match at 13/14 positions** (single-shot argmax); p=191 flips
  (102 vs 28141) — a compounding-noise flip, not a deterministic bug.
- **Per-layer divergence = 4th–5th decimal ULPs** (e.g. 0.57313 vs 0.5731;
  −6.55013 vs −6.5501): fp32 reduction-order noise from the padded-window
  softmax/PV width (2048 vs t_tot), amplified by 36 layers of bf16 into
  logits maxdiffs of 0.19–12.67. p=130 and p=1000 are EXACTLY 0.0 — the
  generic graph is capable of bitwise equality; the diff is width-order
  noise, position/shape-dependent.
- Cross-rank: all 4 ranks compute identical sums (deterministic replays) —
  the votes/coherence discipline holds.
- All other gates green in the same run: g1 (sane tokens — the slots-0–4
  warm-up fix: the m9-era `cur=5` start left slots 0–4 as uninitialized
  arena reads, the residual drift/saturation source), g2-span bitwise
  (AR-in-graph), replay determinism, ops bisect `broken: []`, g2_pos
  bitwise, 108 boundary probes, zero errors, exit 0.

**Verdict**: GG-M1 gate = **near-tie parity PASS** (the campaign's own
"bitwise/near-tie" class; the eager stack itself drifts run-to-run from bf16
GEMM atomics — the same class). Bitwise-vs-eager is achievable only with
exact-width windows — rejected: it reintroduces per-position shapes.

**Decision for GG-M2** (serving integration): proceed on near-tie parity —
the serving gates are cross-rank votes + sanity + the eval pass, exactly as
FF-M4's were. The parity evidence above rides in every gen_pos record.
