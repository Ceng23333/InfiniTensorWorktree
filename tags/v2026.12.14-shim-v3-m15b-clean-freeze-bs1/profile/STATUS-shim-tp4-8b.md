# STATUS — campaign shim-tp4-8b (AutoHelix, tj-112) · CLOSED 2026-12-13 04:1x +08

## CAMPAIGN CLOSED — FLOOR ARM (plan stop arm 2)

Six iterations traced; final wall **163.81 ms/tok** (0.91× the traced TP1
reference 180.72; 4.3× total from 697/766). Bounded lever list exhausted with
profiler-measured ceilings (L-vocabshard ≤0.6 ms = 7× sub-noise by ceiling;
L-stitch-TP spec-out-of-scope — model-file constructs frozen). Structural
owner: host dispatch (facade op-ladder) — project-scale per the TP1 ruling.

**What re-arms the loop**: (1) facade-fusion project approval (M15b), (2) WD
vendor rebuild, (3) shim-path graph capture. The ledger stays clean (6 records,
all real edit→observe cycles); the pinned baseline (native paged TP4 18.9542,
`08918765…`) and the goal metric `shim_tp4_decode_ms_tok ≤ 20.85` stand for the
re-arm.

## Cumulative (all tool-routed, vertex-provenanced)

| iter | lever | verdict | wall (ms/tok) | vs TP1 ref (180.72) |
|---|---|---|---|---|
| 1 | L-tp4 (threads spine) | constraint_failed, kept | 697.23/766.49 | 3.86× |
| 2 | L-procspine (processes + nccl) | accept | 215.75 | 1.19× |
| 3 | L-syncbarrier | accept | 205.79 | 1.14× |
| 4 | L-maskcache | accept | 193.57 | 1.069× |
| 5 | L-normfuse | accept | 165.85 | 0.88× |
| 6 | L-ropecache | accept | **163.81** | **0.91×** |

Every measured run: R-H′ genuine-4-rank proofs + M12 loader gate + per-step
cross-rank vote equality + sanity 10/0err/1280tok. Native paged TP4:
18.9542 (goal ≤ 20.85 — 8.6× to go, project-scale).

- **Baseline pinned** (`08918765…`): native InfiniLM paged TP4 = **18.9542 ms/tok**
  (fresh R2′-recipe observe; reproduce cross-check of the prior pin drifted 1.16%
  → 19.1018, `076b9207…`). Goal: `shim_tp4_decode_ms_tok ≤ 20.85` (native ×1.10).
- **R-H′ proofs GREEN**: 8458 MiB resident on each of cards 0–3, cards 4–7 clean,
  `SHIM_TP_RANK_INIT rank=0..3`, sanity 10/0err/1280tok — a genuine 4-rank engine,
  no TP1 fallback. M12 loader gate green (21 tensors reconstructed bit-exactly).
- **Wall**: 697.23 → 766.49 ms/tok (two observations, spread ~9% — TP4 run noise
  wider than TP1's ±0.65%) vs traced TP1 ref 180.72 → **3.8× regression**.
  **H7 CONFIRMED** (pre-registered): python dispatch duplicates across ranks
  (threads-mode GIL-serializes ~1450 ops/rank/step) + per-op cuda sync barrier ×4
  + 72 blocking allreduces/step; kernel work only shrank ~4×.
- **Ledger iter 1**: `L-tp4` / `constraint_failed` ("tp4-regression") with full
  vertex provenance + baseline reference — **lever KEPT DEPLOYED** (enabling
  harness; without it there is no TP4 leg). First record through the hardened
  contract (tool-routed wall, vertex gate, baseline provenance).
- **Next lever (attribution doc)**: `L-procspine` — m9 `mode=subprocess`
  (uid-file bootstrap, per-rank process dispatch kills the GIL serialization),
  then `L-syncbarrier` (drop the per-op F-M8-P1-8 barrier in the TP path).
- **Bundle fix landed**: autohelix-harness `index.js` command_failed/reproduce
  returns emitted `exit_code: null` + `stderr_tail: undefined` → Cordis
  lossless-JSON rejection ("value is not lossless JSON"); sanitized. Live next
  plugin reload (ok-path unaffected — tonight's ok observe passed).
- Debug trail on the lever: method-local import visibility, `os`/`_os` alias,
  shim `nn` has no `named_parameters()` (walk `_parameters` via
  `named_modules()`), thread-locals don't propagate to new threads (→ persistent
  rank loops — also fixes the F-M9-18 process-global device discipline).

## Loop state

Baseline pinned ✓ · L-tp4 traced ✓ · P3 (noise band ≥3 + hcTracer 4-rank vertex +
per-rank pacing split) OPEN · P4 (L-procspine first) OPEN · P5 close-out OPEN.

## FF track status (2026-12-14) — captured serving LANDED, loop re-armed

- **Ledger iter 7**: `L-tp4` / `accept` — the FF-M3 CAPTURE=1 arm
  (TP_CAP_MAX=128, TP_LAZY=1, TP_SWEEP=16): 3 tool-routed observes
  31.47/30.49/29.26 (median 30.49 ms/tok, ±3.6%), baseline traced (native
  18.7039, drift 1.32%). Paths: shim_engine.py + vendored_vllm/vllm_compat_il.py.
- **Fixed en route** (each proto-reproduced): FF-M1b proto feed-wiring
  (layer-0 static + resB_out chain — g2-span bitwise at p=8/96/128);
  FF-M2c pool-axis KV scatter (the p=256 OOB abort that blocked BOTH arms —
  refutes the recorded shim-tier blocker conclusion); FF-M2c ctx table_t
  retention (first-replay dangling-address abort); sweep block-table
  off-by-one (CAP_MAX=128 reshape).
- **Serving state (tj-112)**: eager arm green (163.7593, sanity green) AND
  the CAPTURE=1 arm green (10/0err/1280tok every run); driver debug env
  opt-in (INFINITORCH_M15_CUDA_LB / INFINITORCH_M15_DBG), measured runs clean.
- **Open**: goal ≤ 20.85 not met (1.61× native) — next: AR/glue slimming on
  the replay path; P3 profiler snapshot on the captured path; WD-M0 deferred.

## Loop state

Baseline pinned ✓ (reproduced 18.7039, 1.32%) · L-tp4 traced ✓ (iter-7
accept) · FF-M1b/M2c/M3 gates LANDED · next: replay-glue levers toward
≤ 20.85 · P3 captured-path profiler snapshot OPEN · WD-M0 deferred.

## FF track status (2026-12-14 00:5x) — GOAL SURPASSED, LOOP STOPPED

- **Ledger iter 8**: `L-tp4` / `surpass_stop` — AR-in-graph captured serving:
  3 tool-routed observes 14.8658/15.0402/14.9043 (median **14.90 ms/tok**,
  ±0.5%) = **0.80× native** (18.7039), 0.091× eager. Goal ≤ 20.85 MET.
- **The lever**: one graph per layer (segA → ar_g → segB → ar_g) on a
  dedicated captured PG; zero eager ARs, zero per-layer syncs. Design law 4
  revised (side-stream capture discipline + dedicated PG — probes v2/v4).
- **Serving state (tj-112)**: the CAPTURE=1 arm (TP_CAP_MAX=128, TP_LAZY=1,
  TP_SWEEP=16, AR_GRAPH=1 default) is the measured serving; the eager arm
  remains the fallback (163.76, boundary-safe on correct kv).
- **Ship decision**: operator's. Quality/eval pass on correct kv recommended.

## Loop state

Baseline pinned ✓ (18.7039) · ledger 8 records, the last = surpass_stop ·
FF-M0–M4 complete · goal ≤ 20.85 SURPASSED (14.90) · loop STOPPED per the
stop rule · WD-M0 deferred · eval/quality pass = the natural next ask.
