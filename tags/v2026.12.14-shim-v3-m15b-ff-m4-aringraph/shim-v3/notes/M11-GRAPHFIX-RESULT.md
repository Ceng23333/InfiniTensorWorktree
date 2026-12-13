# M11 L-graphfix-on — A/B RESULT (InfiniLM native production path, TP=4)

Date: 2026-12-11 00:01–00:04 +08:00 · Host: tj-112 · Production surface:
hybrid-graphfix ISO (`/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix`,
`inference_server.py` FastAPI + AsyncLLMEngine in-process)
Shared-arg contract per `MILESTONE-M11-prod-adaptive-20261210.md`: both arms byte-identical
except `--enable-graph`. Workload: leg_stream_probe fiducial — 10 sequential streaming
requests, 128 tok, client-side decode accounting (p50).

## Result

| arm | `--enable-graph` | decode ms/tok p50 | sanity |
|---|---|---|---|
| A `M11_BPprodTP4_graphoff` | off (shipped default) | **36.928** | 10 req / 0 err / 1280 tok ✔ |
| B `M11_BPprodTP4_graphon` | **on** | **28.9944** | 10 req / 0 err / 1280 tok ✔ |

**`--enable-graph` alone: −21.5% (36.93 → 28.99) on the native production path at TP=4.**

## Context (accounting caveats apply — see below)

| reference | ms/tok | accounting |
|---|---|---|
| BP-prod tp=1 (LEG-PROD-RESULT) | 28.24 | client-side streaming (same probe) |
| **BP-prod tp=4 graph OFF (this A/B, Arm A)** | 36.93 | client-side streaming |
| **BP-prod tp=4 graph ON (this A/B, Arm B)** | **28.99** | client-side streaming |
| shim paged BP-TP4 (matrix rerun) | 34.14 | server-internal via evalscope |
| VL-TP4 vendored vllm (matrix rerun) | 39.27 | server-internal via evalscope — ⚠ **eager** (`enforce_eager: true`), see correction 2b |
| VL-prod tp=1 (LEG-PROD-RESULT) | 13.29 | client-side streaming |

Readings:
1. **F-M9-24 closes as predicted**: the eager production entry's dispatch gap
   (168.7 launches/tok, 2.44 ms/tok host submit) was worth ~21% at TP=4; one flag
   recovers it. No code change — the engine already owned the graph machinery.
2. **Milestone bar met**: the stated bar for graph-enabled BP-TP4 was ≤ VL-TP4 (39.27);
   28.99 beats it by ~26% (cross-accounting: 28.99 is client-side, 39.27 server-internal —
   direction robust to the ±5% semantics band, magnitude directional).
   - **2b. Correction (M11.1, 2026-12-11):** the 39.27 was the *eager* VL wrapper, not
     compiled graphs (the VL matrix leg ran `enforce_eager: true`). Graph-enabled VL-TP4
     measures **6.82** at fid128, so reading 2's "beats it by ~26%" compared graph-on BP
     with eager VL. The −21.5% A/B (reading 1) is unaffected; the comparison to VL is
     superseded by `leg-campaign/M11.1-FAIR-MATRIX-RESULT.md`.
3. **TP=4 production parity with tp=1**: graph-on TP=4 (28.99) ≈ tp=1 production
   (28.24, +2.7%) — the graph-on arm recovers everything TP=4 scaling was losing on the
   production entry (graph-off TP=4 was 31% WORSE than tp=1: 36.93 vs 28.24).
4. VL-prod tp=1 remains the served-latency frontier (13.29 client-side, compiled graphs +
   FULL_AND_PIECEWISE + chunked prefill + prefix caching, F-M9-25) — not comparable to
   the BP line, listed for honesty.

## Campaign linkage

- Entry gate: TP=4 ladder campaign passed (G1 8/8 served cells; G2 CP gen32/64/256 all
  bitwise+votes+sane on the **iter-4 `L-lockstepspan` tree `96191792`**; G3 datum
  gen256 = 23.57 ms/tok, cell ~3 min — the twice-timed-out (25/50 min) capture wall fixed
  in campaign iters 3–4, ledger 4 records: L-capstream, L-capattn, L-spanpool,
  L-lockstepspan); G4 VL drift adjudicated (ladder VL 36.3–38.4 ≈ rerun band, regime not
  regression).
- The A/B ran on the **shipped engine tree** (no InfiniLM code edits); the harness frozen
  tag `v2026.12.10-shim-v3-m10-cptp4` md5 `425aded7` is preserved as the published
  diagnostic tree; campaign ledger records iters 3–4 as the capture-economics levers.
- Bookkeeping note: the arms' row schema's `sanity_requests`/`sanity_gen_tokens` fields
  read the wrong probe-json keys (null in rows) — sanity is attested by the probe diag
  lines (`diag_requests=10 diag_errors=0 diag_total_tokens=1280`) and probe rc=0.

## Addendum — `L-ladder-tune` sweep (2026-12-11 00:18–00:31 +08)

Patch applied to the ISO tree first (`infinilm/compile/env.py` md5 `1252453577…` →
`2b096e095d…`, byte-verified against the patched copy; revert file
`env.py.pre-laddertune`). 5 env-only cells, fid128 probe, graph ON, all rc=0:

| cell | env | decode ms/tok p50 |
|---|---|---|
| tune0_reanchor | (none) | 29.52 |
| tune1_ladder_trim | `INFINI_AOT_STEP_LADDER=512,1024,2048,4096` | 28.23 |
| tune2_max2048 | `INFINI_AOT_STEP_MAX=2048` | 28.54 |
| tune3_budget4096 | `INFINI_MAX_NUM_BATCHED_TOKENS=4096` | 28.83 |
| **tune4_budget4096_lp** | budget 4096 + `INFINI_LONG_PREFILL_THRESHOLD=2048` | **27.03** |

Best cell **tune4 = 27.03** (−8.4% vs re-anchor; cumulative −26.8% vs graph-off Arm A
36.93). Behavior-neutrality of the patch verified: tune0 reproduces the A/B graph-on arm
(29.52 vs 28.99, within run regime). Caveat: single cells — the day's run-regime spread
is ±3–8% (F-TP4-4 analogue), so confirm tune4 with 2–3 repeats before citing it as the
tuned production config. GPUs clean after the sweep.

## Addendum 2 — shim leg gets the production config too (2026-12-11 00:34 +08)

`eval_8b_server_infinilm_paged.py` hardcoded `enable_graph_compiling=False` — every shim
BP-TP4 matrix number was eager. Wired an env pass-through (`BP_ENABLE_GRAPH`, default 0 =
shipped behavior; server md5 `9783cf89…`, backup `.pre-graphflag`) and ran the fid128 A/B:

| arm | decode ms/tok p50 | sanity |
|---|---|---|
| `BP_ENABLE_GRAPH=0` (re-anchor) | 34.38 | ✔ (matches 34.14 rerun — neutral) |
| `BP_ENABLE_GRAPH=1` | **19.67** (p90 19.96, mean 19.44) | ✔ exact tokens, flag recorded true |

The graph-on **shim** path (19.67) is now the fastest TP=4 served BP configuration
measured — below the production entry graph-on (28.99) and the CP harness band (22–23.6).
Sub-milestone **M11.1** opened for all-served-legs fairness + the CP-TP4 served column
(see MILESTONE-M11.1-SERVED-GRAPH-FAIR-20261211.md). Artifacts:
`artifacts/m9/m11_bp_shim_graphab_20261211/`.

## Next (per milestone, all human decisions)

- `L-ladder-tune` (stage 3): bucket-ladder env patch + sweep driver are prepared and
  mirrored (`patches/infinilm-aot-ladder-env-20261210.patch`,
  `tests/run_m11_ladder_tune_20261210.sh`) — apply the patch to the ISO tree only now
  that the A/B baseline is banked, then sweep `INFINI_AOT_STEP_*` /
  `INFINI_MAX_NUM_BATCHED_TOKENS` on the graph-on arm.
- Ship/land/retag of a graph-on production entry: human (R7); any served-latency claim
  must state the F-TP4-6-analogue warm-up behavior of the engine's graph path and this
  note's accounting caveats.

## Files

- `artifacts/m9/m11_graphfix_tp4_20261210/results.jsonl` + probe JSONs
- `logs/m9/m11_arms_launcher.log`, `logs/m9/m11_graphfix_tp4/*_server.log`, `*_probe.log`
- Gate artifact: `artifacts/m9/matrix_tp4_ladder_20261210/matrix_tp4_ladder.jsonl` (16 rows)
- Drivers: `tests/run_m11_graphfix_tp4_20261210.sh` (A/B),
  `tests/run_tp4_ladder_20261210.sh` (gate), `tests/run_tp4_matrix_rerun_20261210.sh`
  (references), campaign ledger `leg-campaign/cp-tp4/ledger.jsonl` (4 records)
