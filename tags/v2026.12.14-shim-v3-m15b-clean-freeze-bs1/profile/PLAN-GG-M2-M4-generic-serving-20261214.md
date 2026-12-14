# PLAN — GG-M2 / GG-M3 / GG-M4 (generic decode graph → serving, ladder, records)
# 2026-12-14 +08 · parent: PLAN-generic-decode-graph-20261214.md (§5/§8) ·
# host: tj-112 · tree: shim-v3 · base: tag v2026.12.14-shim-v3-m15b-ff-m4-aringraph
# (GG-M1 near-tie PASS recorded in the parent plan §8 — this doc executes the
#  remaining three milestones EXACTLY, no re-litigation of settled decisions)

## 0. Where things stand (verified on host 2026-12-14 09:0x +08)

- GG-M0/M1 DONE: `FF_GENERIC=1` in `tests/ff_capture_proto.py` — 14-position
  sweep 13/14 token-identical, p=130/1000 bitwise 0.0, worst logits maxdiff
  12.67 (width-order noise class), all 4 ranks exit 0 (`/tmp/ff_proto_gg10.txt`,
  finished 08:22 +08). Verdict + GG-M2 decision recorded (parent §8).
- Serving truth: `shim_engine.py` per-position captured serving at **14.90
  ms/tok** (iter-8 `surpass_stop`, AR-in-graph, goal ≤ 20.85 surpassed).
  The **eval/quality pass is still OWED from FF-M4** — GG-M3 collects it.
- Rollback safety: the per-position policy is frozen at the tag above;
  every GG-M2 change is ADDITIVE and env-gated — the tag re-deploys clean.

## 1. GG-M2 — generic mode in the serving engine (`shim_engine.py`)

### Objective

One set of 36 layer graphs captured ONCE per rank at worker startup, replayed
at EVERY decode position; the sweep/lazy/budget machinery takes ZERO part in
measured traffic. Env-selected alongside the per-position mode (rollback kept).

### Mode selection (one knob)

`INFINITORCH_M15_TP_GENERIC=1` (requires the existing
`INFINITORCH_M15_TP_CAPTURE=1` master gate — pool/pool_backend/stream setup
and the G1 insurance block stay shared). `GENERIC=0` ⇒ bit-identical legacy
behavior (per-position capture_range/lazy/eager ladder, lines 377–503 as
deployed). `GENERIC=1` ⇒ capture_range job answers
`{"captured": 0, "generic": true}` and the step dispatch calls
`_generic_replay` unconditionally for T==1.

### Work items

| # | item | exact anchor in shim_engine.py |
|---|---|---|
| W1 | **Generic assets at worker init** (after the G1 block, before `_capture_at`): full-range rope tables `g_COS/g_SIN [MAXL=4096, HD]` bf16 (L-ropecache formula — proto lines 780–801); `g_table = arange(W//BS)` int32 with `W = int(env INFINITORCH_M15_TP_GEN_WIN, default 4096)`; `g_lanes arange(W)`; `g_total/g_slots` int64[1] statics; `g_min [1,1,1,W]` bf16 −3.3895e38; `g_zero`; dedicated `g_pool = graph_pool_handle()` + `g_ws` stream. **Init-time assert**: `g_COS/g_SIN` rows bitwise ≡ the serving rope cache at p ∈ {0, 1, 127, 255, 4095} (assert vs `att.rotary_emb` eager output) — the proto proved ≡ the cache rows; the serving cache is the same formula, the assert makes it a gate, not a hope. **Pool-zero invariant**: zero all `svc.views` k/v at init (the finiteness invariant — 0-weight × garbage must be 0×finite; proto lines 923–926) | after line 259 |
| W2 | **`_segA_generic(li, hidden, residual)`**: identical to `_segA` (lines 190–209) through qk-norm; then generic rope (`g_COS/g_SIN.index_select` by the position static + `g_apply`), KV append by device-index scatter (`b_t = g_slots//BS`, `o_t = g_slots%BS` — serving slots are the contiguous virtual table, slot=p, exactly the proto discipline), padded-window scores over `svc.views[li]` gathered by `g_table` (proto lines 832–859 verbatim: mask `torch.where(g_lanes < g_total, g_zero, g_min)`, softmax fp32→bf16, `aw @ v4`), `o_proj.forward_partial`. segB is the UNCHANGED `_segB` | new, next to `_segA` |
| W3 | **Startup-once capture `_generic_capture()`**: warm the exact chain eagerly on `g_ws` (proto lines 864–873 pattern), then ONE graph per layer = `segA_generic → ar_g(_AR_GPG) → _segB → ar_g` (36 graphs, tuples `(g, pA, resA, pB, resB)` — same shape as the FF-M4 per-position tuples so `_captured_replay`'s replay loop shape is reused), single shared `g_pool` on `g_ws` (36 graphs ≪ the 16-per-chunk-pool OOM threshold; measured pool size logged at capture). The chain reads ONLY generic statics + pool views — NO feed-ctx tensors (proto lines 878–880 note); the FF-M2b ctx-retention hazard class is structurally absent. Log `TP_GENERIC rank=r: captured 36 layer graphs (win=W) in <t>s` — the startup-capture wall is a RECORDED datum (TTFT trade vs the per-position 1.5 s/position) | new; called at init when GENERIC=1 |
| W4 | **`_generic_replay(bundle)`**: `p = past`; refresh statics — `g_total.fill_(p+1)`, `g_slots.fill_(p)`, position static `fill_(p)`, `st_ids.copy_`, `st_embed.copy_(embed(st_ids))` (proto `generic_step` lines 897–920); `g_table` needs NO refresh (contiguous virtual table, B=1 — M15 finding #4; a request block assignment that is NOT `range(used)` is a decline-log + eager fallback, checked per step against the bundle); replay the 36 graphs back-to-back (stream ordering carries the chain — FF-M4 discipline, zero eager ARs); tail identical to `_captured_replay` lines 364–367. Guard: `p+1 > W` ⇒ log + eager `face.step` (cannot trigger at max_len 4096 ≤ W; insurance only) | new; dispatch at line 452 |
| W5 | **Hot-path removal (env-guarded)**: GENERIC=1 ⇒ capture_range ignored (W0 reply), the lazy branch and CAP_MAX/SWEEP/LAZY knob reads are bypassed entirely (the knobs stay alive for GENERIC=0 rollback). Branch log per step: `step p=<p> branch=generic` — the ledger/observe diag can then assert **0 captures / 0 lazy builds in measured traffic** (the m11 rule) from the server log alone | lines 377–431, 452–503 |

### GG-M2 gate stages (order; host-exclusive, driver preflight discipline)

| stage | what | PASS criterion |
|---|---|---|
| G-A assets | W1 init asserts on all 4 ranks | rope rows bitwise ≡ at all 5 sampled positions; pool zeroed; init log lines present |
| G-B startup capture | W3 runs at server start (GENERIC=1) | 36/36 graphs captured, rc 0, capture wall recorded; server /health ready inside the driver's 240×5 s window |
| G-C in-engine parity probe | at startup, generic vs `_pw_token` at p ∈ {8, 96, 128} (ctx-fed eager reference, 72-sum alignment optional — the proto already carries the class evidence) | token match ≥ 2/3 positions per rank OR exact-match + recorded near-tie maxdiffs; NO deterministic mismatch pattern (any position wrong on all ranks with large maxdiff ⇒ STOP, back to proto) |
| G-D R-H′ + sanity | driver proofs on the GENERIC arm | residency + rank-init proofs; probe 10/0err/1280tok |
| G-E steady state | 3 tool-routed observes at the canonical cell (gsm8k200 default, 128 tok) | p50 recorded per observe; **advisory band ≈ 14.90 ±8%** (integration-regression tripwire: > 163.81 eager band ⇒ metrics_reject + revert); server log shows `branch=generic` everywhere, 0 capture/lazy lines in traffic |
| G-F ledger | iter-9 first GENERIC record | full vertex provenance (startup-capture wall, parity probe results, p50 trio) |

**Non-goals (GG-M2)**: no bucketed windows (single W=4096 set covers the whole
ladder: max total_kv = 2048-in + 1024-out = 3072 < 4096; buckets are a
measured follow-up ONLY if the ladder shows the padded-window cost of §3 of
the parent plan); no B>1; no TTFT/startup tuning; no edits to the
per-position path beyond the env branch; no frozen-module edits; no
`generate()` changes.

## 2. GG-M3 — io-length ladder, tool-routed + the owed eval/quality pass

### Ladder cells

in ∈ {128, 512, 1024, 2048} × out ∈ {128, 512, 1024} — 12 cells, 3 observes
each (fresh server per observe — the `shim_tp4_observe.sh` pattern is the
unit of an observe; 36 server cycles ≈ 4–6 h host-exclusive).

| in-cell | dataset | status |
|---|---|---|
| 128 | `/private/zenghua/evaldata/gsm8k200/default_test.jsonl` | exists |
| 2048 | `/private/zenghua/evaldata/gsm8k200-ctx2k` | exists |
| 512, 1024 | `gsm8k200-ctx512`, `gsm8k200-ctx1k` | **one-time prep** (W-L0): build with the same tokenizer-length discipline as the ctx2k/ctx4k sets; verify lengths BEFORE any observe |

Driver `tests/gg_ladder_20261215.sh`: clones `shim_tp4_observe.sh`; adds
`GEN_CELL_IN`/`GEN_CELL_OUT` env → probe `--dataset … --max-tokens OUT
--limit 10 --warmup 1`; per observe: preflight (pkill + ht-smi tenant check,
fail closed) → GENERIC arm server → R-H′ proofs → probe →
`##autohelix[shim_tp4_decode_ms_tok=<p50>]` + diag lines; appends a jsonl row
(artifacts/gg/ladder_20261215/rows.jsonl: cell, observe#, p50, p90, sanity,
branch-count, capture-wall). All three arms that matter get the canonical
cell as a cross-check: GENERIC vs FF-M4 aringraph tag (14.90 band) vs eager.

### The owed eval/quality pass (FF-M4 debt, collected here)

- Same-day A/B on the SAME subset: **eager arm (CAPTURE=0) vs GENERIC arm**,
  evalscope gsm8k200 general_qa (v1.14.1 installed), LIMIT=10, greedy, P=1 —
  the M11.1 fair-matrix protocol.
- **PASS**: the correctness pattern (per-request exact-match vector) identical
  between the two arms on the identical subset; absolute accuracies recorded.
  Rationale: absolute accuracy varies with subset/sampling; the campaign
  question is "did the captured/generic path change the ANSWERS" — the
  corrected-KV FF-M2c fix already moved tokens onto CORRECT kv; this pass
  proves quality parity end-to-end through the production server.
- Plus a long-gen exactness check at (2048-in, 1024-out): the probe's
  10/0err/expected-token gate at out=1024 (the old coverage-cliff point
  (514,512)=126.52 ms/tok collapses — GENERIC has no CAP_MAX to fall off).

### Accept/reject

- Every cell: rc 0, sanity green, 3 p50s with band; reject = bugfix class
  (tool routes it downstream, never a verdict).
- Comparison targets (honest): GENERIC ≤ eager at EVERY cell; GENERIC ≈
  14.90-band at fully-covered short cells; the in-axis now costs only the
  §3 padded-window read (expected +0.15–0.4 ms/step at W=4096).
- Ledger iter-9+ rows per observe with vertex provenance; results note
  `profile/GG-LADDER-RESULT-20261215.md` (numbers only from the runs).

## 3. GG-M4 — records, lock, publish (≤1 session)

1. Parent plan §5 table updated: GG-M2/M3 verdicts + dates + artifacts.
2. `profile/MILESTONES-shim-tp4-8b-rearm-20261213.md`: GG section appended
   (the M15 summary convention — a summary lands in tj lustre at every
   BLOCKED/COMPLETE transition; this is the COMPLETE transition).
3. `profile/FINDINGS-shim-tp4-8b.md` + `profile/STATUS-shim-tp4-8b.md`
   updated (the generic-mode findings: startup-capture wall, padded-window
   measured cost, any bucket decision).
4. Facts tree: staged ladder/eval artifacts (rows.jsonl, eval A/B, probe
   jsons, server-log branch counts) per the campaign facts convention.
5. Lock + publish per house convention: tag
   `v2026.12.<lock-day>-shim-v3-gg-genericgraph` (cptp4-tagstage; tarball
   sha256 recorded; exact name at lock), QUICKSTART note if the GENERIC arm
   becomes a documented on-demand recipe (driver env line only).

## 4. Sequencing / discipline

- All measured phases host-exclusive: the driver preflight is fail-closed;
  GG-M2 G-A–G-C are startup-time probes INSIDE the server bring-up (no extra
  host time); the ladder is one host-exclusive block (~4–6 h) — schedule it
  as one session, monitor, no concurrent tenants (ht-smi gate enforces).
- GG-M2 code work is 1–2 sessions; **no wall re-measurement happens before
  G-D/G-E** (correctness first — the FF-M1b lesson).
- Rollback at ANY stage: `GENERIC=0` re-deploys the tagged per-position
  behavior bit-identically; revert = re-deploy the tagged lever files
  (`shim_engine.py` only — the only file GG-M2 touches, plus the new ladder
  driver + prep datasets which are additive files).
- ssh to tj-112 resets occasionally (exit 255, recorded M11.1) — no measured
  phase depends on an interactive session; the drivers are nohup-safe.

## 5. Risks (GG-M2-specific, from tonight's code reading)

- **Feed-ctx interplay**: the generic chain must not read feed-owned tensors
  (structurally satisfied — W2/W3 read statics + pool views only); the
  parity probe (G-C) runs `face.feed` OUTSIDE capture for the eager
  reference — keep it after capture, on the default stream.
- **Startup capture time** inside the driver's ready window: proto capture of
  36 graphs ≈ minutes; if the 240×5 s health window is exceeded, raise the
  window in the ladder driver (recorded, not silent).
- **Pool zeroing cost at init**: ~67 MB k+v per rank — trivial; do it ONCE at
  init, never in traffic.
- **Window vs total_kv**: W=4096 covers every ladder cell; the `p+1 > W`
  guard is insurance only — if it ever fires, that's a config error, logged
  + eager, never silent.
- **Block-table assumption**: GENERIC assumes the contiguous virtual table
  (`range(used)`, B=1 campaign truth). The W4 per-step check turns any
  violation into a logged eager fallback, not a wrong answer.

## 6. References

`PLAN-generic-decode-graph-20261214.md` (parent: why + GG-M1 result §8) ·
`tests/ff_capture_proto.py` FF_GENERIC=1 block (lines 773–960: the exact
generic chain to port) · `shim_engine.py` (lines 168–176 knobs, 261–325
`_capture_at`, 327–369 `_captured_replay`, 377–431 capture_range, 452–503
step dispatch) · `tests/shim_tp4_observe.sh` (the observe unit) ·
`tests/run_tp4_ladder_20261210.sh` (ladder jsonl-row precedent) ·
MILESTONE-M15-SUMMARY-20261212.md (record conventions) ·
MILESTONES-shim-tp4-8b-rearm-20261213.md (FF history: iter-7 30.49, iter-8
14.90 `surpass_stop`, eval debt note).
