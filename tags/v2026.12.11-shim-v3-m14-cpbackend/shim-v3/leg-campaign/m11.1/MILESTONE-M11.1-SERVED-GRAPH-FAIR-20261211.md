# MILESTONE M11.1 (sub-milestone of M11) — productive config on ALL served legs,
# gated by a CP-TP4 column in the Served legs × I/O ladder

Date: 2026-12-11 · Status: **GATE PASSED · COMPLETE** (kick-off 06:55, column done 08:19 +08; result below, plan retained)
Parent: MILESTONE-M11-prod-adaptive-20261210.md (GATE-PASSED; graph-on accepted)
Host: tj-112 · Surfaces: shim tests server (BP), vendored mars vLLM (VL), captured TP4
server (CP — built in this milestone: `tests/m11_cp_tp4_server.py`), InfiniLM production entry (done in M11).

## Objective

Make the Served legs × I/O ladder matrix (Section A of TP4-FULL-MATRIX.md) a
**fair, graph-enabled, all-legs table**: every served leg runs the productive config
(graph compiling ON, matched step-budget/prefill envs), and **CP-TP4 gets its own served
column** instead of being harness-only. Completion gate: a CP-TP4 column exists in
Section A across the ladder cells.

## Work items

| # | item | surface | state |
|---|---|---|---|
| 1 | BP shim leg: `BP_ENABLE_GRAPH` pass-through (server edit md5 `9783cf89…`, backup `.pre-graphflag`; default 0 = shipped behavior) | `eval_8b_server_infinilm_paged.py` | ✅ DONE — fid128 A/B: OFF 34.38 (re-anchor ≈ 34.14 ✔ pass-through behavior-neutral) → **ON 19.67 (−42.8%)**, sanity exact (10/0/1280) |
| 2 | BP production entry: `--enable-graph` + tune4 envs | hybrid-graphfix ISO | ✅ DONE in M11 (36.93 → 28.99 → 27.03) |
| 3 | VL leg fairness: matrix ladder ran `enforce_eager: true` — flip to graph-enabled (`enforce_eager: false`; vendored vllm serves compiled FULL_AND_PIECEWISE per F-M9-25) | `EVAL_VLLM_ARGS` in the rerun/ladder drivers | ✅ **DONE** (S1, 06:55–07:22) — 5/5 cells; VL 36.3–39.3 → **5.97–6.82** ms/tok (−82 to −84%) |
| 4 | **CP-TP4 served column (THE GATE)**: serve from the campaign's captured TP4 decoder — `tests/m11_cp_tp4_server.py` = the arm-CP HTTP shell around `CapturedTP4` (iter-4 tree `96191792`, **unmodified**), thread per rank on cards 4–7, arena sized for served context (`build_graphs(max_len=8192)`), carrying the iters 3–4 mechanisms verbatim (per-span fresh pools, per-span 4-rank lockstep barriers). *Correction vs the original wording:* "wire `DistConfig(tp_device_ids)`" does not apply — the tp1 CP server builds through `m8_vllm_paged.build_all` (single-device vendored-vLLM paged KV; no `DistConfig` anywhere in that stack); the TP4 captured path that exists is the campaign's `CapturedTP4` (see decision D1) | `tests/m11_cp_tp4_server.py` + `tests/run_m11_1_cp_tp4_column_20261211.sh` | ✅ **DONE — THE GATE IS MET** (S3, 07:30–08:19) — 5/5 served cells; parity ✔ at each cell's context length |
| 5 | Fair rerun of Section A: all legs graph-enabled, full ladder (fid128 + in2k/in4k × 128/512) → fair matrix v2 | drivers | ✅ **DONE** — fair matrix v2, 15/15 cells sane (`leg-campaign/M11.1-FAIR-MATRIX-RESULT.md`) |

Ship/retag and any served-latency claims: human decisions, with per-block accounting
caveats restated (server-internal vs client-side; run-regime ±3–8%).

## Execution plan (kick-off 2026-12-11 06:55 +08)

| stage | what | artifacts (host `shim-v3/`) | state |
|---|---|---|---|
| S1 | **Graph-fair sweep** — BP shim `BP_ENABLE_GRAPH=1` and VL `enforce_eager:false`, 5 cells each (fid128 + in2k/in4k × 128/512), cards 0–3, LIMIT=10 greedy P=1, uniform window per leg (8192) | `tests/run_m11_1_graphfair_sweep_20261211.sh` → `artifacts/m9/m11_1_graphfair_sweep_20261211/graphfair_sweep.jsonl` | ✅ done 06:55–07:22 (10/10) |
| S2 | **CP-TP4 served server** (gate build) — compile-checked, deployed; frozen tree untouched | `tests/m11_cp_tp4_server.py` | ✅ built + CPU mock-test all pass |
| S3 | **CP-TP4 column** — one capture-once server on cards 4–7 (:8813); per cell: `/admin/warm` (graphs built ahead of traffic, span by span) → parity probes at that context → evalscope → row | `tests/run_m11_1_cp_tp4_column_20261211.sh` → `artifacts/m9/m11_1_cp_tp4_column_20261211/cp_tp4_column.jsonl` | ✅ done 07:30–08:19 (5/5) |
| S4 | Fair matrix v2 + result note + provenance fixes; mirror to `notes/` + lustre; facts + review page | `leg-campaign/M11.1-FAIR-MATRIX-RESULT.md` | ✅ done |

**Design decisions, item 4 (gate build):**

- **D1 — serve from the campaign's `CapturedTP4`.** It is the only TP4 captured path that exists (thread per rank, eager ctypes infiniccl collectives between per-rank graph replays — the `m9tp4_runner.py` measured system). The tp1 CP server's stack has no TP dimension to wire.
- **D2 — zero edits to the frozen module.** Arena length was always a parameter (`build_graphs(max_len=…)`; only the harness CLI never passed it) → `CP_TP4_MAXLEN=8192`; rope table via `TP4Rank(max_tokens=2048)`; long prompts prefill through the same `TP4Rank.forward` in 1024-token chunks (incremental cache, bounds the transient T×S score matrix at 5k context).
- **D3 — capture-once, monotonic graph accumulation** (the tp1 CP server's gm83 serving model). The driver warms graphs AHEAD of measured traffic via `POST /admin/warm {"positions": N}` using the module's own `_build_attn_graphs` with exactly the span boundaries `decode_step` would build lazily; any lazy build inside a served request is counted (`lazy_build_requests`) and must be 0.
- **D4 — campaign gates, fail closed:** captured-vs-TP4-eager token parity recomputed in-process (short canonical probe at startup + a long probe at each cell's own context length after every warm; parity failure → cell not served) and cross-rank votes on every step of every request. Eager fallbacks are diagnostics (campaign semantics).
- **D5 — accounting in the same family as the other legs:** per request `decode_ms_per_tok` = rank-0 decode-loop wall / nsteps (includes the served path's per-step barrier + argmax sync); per-step `decode_step()` p50 recorded alongside; cell metric = p50 over the 10 requests.
- **D6 — measured phases never share the host:** S3 is gated on S1's `M11_1_GRAPHFAIR_SWEEP_DONE` marker (S3's preflight also takes over `eval_8b_server` processes).

Warm targets (bound every prompt of the cell: first-10 rows + instruction suffix tokenize to max 127 / 2592 / 5019 tok, + max_tokens + margin): fid128→384, in2k_128→2752, in2k_512→3136, in4k_128→5184, in4k_512→5600 positions. Cells run in increasing context so graphs only accumulate.

**Provenance corrections found while planning:**

- **P1** — work item 1's A/B ran **06:34:54–06:39 +08** (launcher log + artifact mtimes), not 00:34 as first recorded.
- **P2** — the fid128 workload is **~63 prompt tokens** (626 over 10 requests), not "~600 tok" as TP4-FULL-MATRIX.md states; in2k ≈ 2,506 and in4k ≈ 4,936 prompt tokens per request (mean).

## Result — GATE PASSED (2026-12-11, 06:55–08:19 +08)

Full tables, per-cell provenance and integrity checks: `leg-campaign/M11.1-FAIR-MATRIX-RESULT.md`
(assembled from the row files by `leg-campaign/assemble_m11.1.py`; nothing hand-typed).

### Fair matrix v2 — Section A with graphs enabled on every leg (decode ms/tok p50, 10 reqs greedy P=1)

| workload | BP-TP4 graph-on | (eager ref) | VL-TP4 graph-on | (eager ref) | **CP-TP4 served** |
|---|---|---|---|---|---|
| fid128 | **20.06** | 34.14 | **6.82** | 39.27 | **25.15** ✔ |
| in2k_128 | **28.22** | 42.71 | **6.27** | 36.30 | **26.86** ✔ |
| in2k_512 | **28.53** | 43.39 | **6.78** | 37.29 | **28.25** ✔ |
| in4k_128 | **35.77** | 49.70 | **5.97** | 38.38 | **30.52** ✔ |
| in4k_512 | **37.45** | 50.50 | **6.79** | 37.64 | **31.45** ✔ |

15/15 cells sane (rc 0 · 10 requests · exact tokens). CP rows additionally: cross-rank votes ✔ on every step,
captured-vs-eager parity ✔ at each cell's context length, 0 lazy builds, 0 eager fallbacks.

### Work-item outcomes

- **Item 3 (VL fairness)** ✅ — `enforce_eager: false` takes VL from 36.3–39.3 to **5.97–6.82** ms/tok (−82 to −84%), flat across the ladder.
- **Item 4 (CP-TP4 served column, THE GATE)** ✅ — `tests/m11_cp_tp4_server.py` (md5 `a6c51830…`) serves from the campaign's `CapturedTP4`
  (iter-4 tree `96191792…`, unmodified). 5/5 cells. Decode 25.15 → 31.45 ms/tok from ~63 to 4.9k prompt tokens.
  Per-position capture scales flat: 16–24 s per 65-position span, 17–24 KB per graph; 1616 s of capture to cover the whole ladder;
  202,140 attention graphs per rank at 5.6k positions, 11,133 MiB used on card 4.
- **Item 5 (fair rerun)** ✅ — all legs graph-enabled, full ladder (table above).
- **Item 1 / 2** unchanged (shim pass-through; M11 production-entry A/B).

### What the fair matrix changes

- **F-M11.1-1** Every earlier VL-TP4 matrix number was EAGER. VL graph-on is the fastest leg in every cell.
- **F-M11.1-3** M11's bar compared graph-on BP with eager VL: graph-enabled BP is 2.9–6.0× *slower* than graph-enabled VL, not 26% faster.
- **F-M11.1-2** Graphs remove 26–41% of BP's cost, but BP graph-on still pays +87% from ~63-token to 4.9k prompts (VL: −0.5%, CP: +25%).
- **F-M11.1-4/5** The captured stack is level with BP at 2.5k and ~15% faster at 4.9k, ~25% slower at short prompts, and needs a long capture warm-up.
- **F-M11.1-6** Output integrity: BP graph-on byte-identical to eager (50/50); VL graph-on diverges from eager at near-tie tokens (25/50) but agrees with the independent BP stack as often as VL-eager did (19/50 → 19/50).

### Corrections carried into earlier records

- **P1** shim A/B ran 06:34–06:39 (not 00:34). **P2** fid128 is ~63 prompt tokens (not ~600).
- **P3** "VL-TP4 39.27 (compiled graphs)" was eager — annotated in MILESTONE-M11, M11-GRAPHFIX-RESULT and TP4-FULL-MATRIX.

### Incident

- CP column attempt 1 (07:24–07:28) failed on a response-envelope bug (missing `usage.total_tokens` → evalscope
  pydantic rejection after 1 correct request). Fixed; the driver smoke now validates through evalscope's own
  parser; attempt-1 artifacts preserved. CPU-only mock test of the server: all checks pass.

Ship/retag, the next InfiniLM lever (context-dependent paged-path term), and any VL accuracy evaluation: human decisions.

## First datum (work item 1) — shim BP-TP4 fid128 A/B (2026-12-11 06:34–06:39 +08)

| arm | decode ms/tok p50 | sanity |
|---|---|---|
| `BP_ENABLE_GRAPH=0` (re-anchor) | 34.38 | 10 req / 1280 tok ✔ (matches 19:54 rerun 34.14 — pass-through neutral) |
| `BP_ENABLE_GRAPH=1` | **19.67** (p90 19.96, mean 19.44, e2e 2.51 s) | ✔ (`engine_enable_graph_recorded: true`) |

Notable: the graph-on **shim** server (19.67) now beats the graph-on **production entry**
(28.99) and the CP harness band (22.0–23.6) at fid128 — the shim's direct
`engine.generate` path (no AsyncLLM scheduler layer) plus graphs is currently the
fastest TP=4 served BP configuration measured. Driver:
`tests/run_bp_shim_graphab_20261211.sh`; artifacts
`artifacts/m9/m11_bp_shim_graphab_20261211/`.

## Gate detail (work item 4 acceptance)

CP-TP4 column counts when, for each ladder cell (fid128, in2k_128, in2k_512, in4k_128,
in4k_512): server health ✔, evalscope rc 0, gen_tokens exact (1280/5120), 0 errors, rows
in the fair-matrix v2 JSONL with tp=4 + graph-on provenance. Capture-corruption gates
from the campaign (bitwise captured-vs-eager where the path captures; votes match at
TP4) apply to any newly captured segments; iters 3–4 mechanisms (per-span pools,
lockstep barriers) are required design elements, not options.

## Non-goals

- Harness diagnostic tree untouched (frozen tag `425aded7` stays published).
- No B>1 scheduler rewrite beyond what the batched CP server already does.

## References

M11 milestone + GRAPHFIX result (this directory), TP4-FULL-MATRIX.md,
`leg-campaign/cp-tp4/ledger.jsonl` (4 records), iters 3–4 staged diffs.
