# CP-PROFILE RESULT — AutoHelix soft-harness campaign on the CP leg (2026-12-09)

Campaign: `cp-profile-8b` · baseline pin `cp-paged-8b-p1` · host tj-112 ·
tree shim-v3 · metric: `cp_decode_ms_tok` (evalscope CP-leg accounting: 10
sequential requests × 128 `dec.step()` calls, decode-wall p50 — the fiducial
41.84 semantics). Observe = evalscope driving `tests/eval_8b_server_paged.py`
(port 8807, capture-once) via `tests/m9cp_evalscope_observe.sh`; every wall
came from `autohelix_observe` against the pinned baseline
(`integrity 4bb60e17…`), never from profiled runs.

## Headline

**41.5519 → 38.68 ms/tok decode p50 (−6.9%)** after 2 accepted levers;
goal `≤ 28.98` (precisely min(VL-TP1 28.98, BP-TP1 29.07)) **NOT met** —
the remaining gap is vendor/runtime floor, evidenced below. Loop stopped at
iter 2 of 8 per plateau discipline; ship decision stays human.

## Baseline + gates

| item | value |
|---|---|
| pinned baseline | cp_decode_ms_tok = 41.5519 (tol 5%, band 41.4–44.3) |
| goal (stop rule) | ≤ 28.98 (operator: min of the two reference legs) |
| gate | max_regression 2% vs pre-lever observe |
| constraints | gm82 8B stream parity (bitwise vs native HF; grep target corrected to `artifacts/m9/m9cap_gm82_8b.json`) + tree sanity — every iteration |
| observe sanity | 10 requests / 0 errors / 1280 tokens enforced every run |

## Per-lever table

| iter | lever | paths | verdict | before → after | Δ |
|---|---|---|---|---|---|
| 1 | L-roll — rolling contiguous KV scratch (per-(req,layer) decoder-owned scratch; one 2 KB row copy per step; identical-bytes index_select rebuild on any table change) | vendored_vllm/m9_captured_paged.py (`b62e7718`→`242f1751`, +58/−6) | **accept** | 43.3267 → 38.6788 | **−4.65 (−10.7%)** |
| 2 | L-appbatch — append write shape (pre-sliced contiguous `copy_` targets; roll extend from rope rows, no pool read-back) | vendored_vllm/m9_captured_paged.py (`242f1751`→`8ba7812a`, +18/−7) | accept (tie) | 38.6788 → 38.6842 | +0.005 (noise) |

Near-tie log: iter 2's delta is noise-band (+0.014%); gate passed, diff kept
per contract. No bitwise deviation anywhere: gm82 verified the captured
greedy stream BITWISE against native HF with every lever loaded (also ==
eager-ic baseline stream).

## Profiling vertex (attribution; tracer-inflated ~32%, ranking-only)

hcTracer `-t api,stream` over the exact evalscope workload; window after the
last `hcGraphInstantiate`; robust per-name median/trimmed-sum (raw ns; unit
outliers dropped). V-trace re-run after iter 1 (move ≥ 1 ms/tok), per plan
§1.5. Post-L-roll per-step structure (294 captured steps):

| phase | ms/step | count/step | reachability |
|---|---|---|---|
| sync_wait (hcStreamSynchronize, median 98 µs) | 17.56 | 155.1 | vendor/runtime floor (F-M9-22) |
| gemv_device (b16gemv* + splitk) | 11.36 | 502.4 | vendor floor (Ask 1) |
| host_launch_submit (hcLaunchKernel) | 6.98 | 335.2 | eager attention ops; F-M9-5-pinned |
| graph_dispatch (hcGraphLaunch, 290/step) | 5.72 | 289.6 | same replay granularity |
| elementwise_eager (1510/step) | 5.22 | 1510.1 | mostly captured-internal |
| d2d_copies (memcpy HTOA) | 3.68 | 405.3 | bitwise-pinned |
| memcpy_api + device_query_storm | 4.0 | ~7700 | small; storm below python scope |

iter-1 verification: gather `indexSelect` 1.44 → **0.02 ms/step** (73/step →
1.7), host submit 8.83 → 6.98 — the mechanism moved exactly what it claimed.

## Three-way GEMV comparison (BP/VL traces, 2026-12-09 evening — decision evidence)

Same hcTracer `-t api,stream` + evalscope workload run on all three legs;
robust per-name median/trimmed sums; per-token normalization via per-layer
kernel counts (flash-attn = 1/layer/token pins the token count per window).

| stack | GEMV calls/token | GEMV-class ms/token (traced) | decode wall (untraced ref) |
|---|---|---|---|
| CP shim (7 linears/layer, unfused) | ~253 | 10.9 (294-step window) | 38.68 (pin 41.55) |
| BP InfiniLM native (fused qkv + gate_up → 4/layer) | ~145 | ≈9.9 (535-tok window) | 29.07 |
| VL vLLM eager (fused, same structure) | ~145 | ≈9.9 (368-tok window) | 28.98 |

Per-kernel medians are IDENTICAL across BP and VL (wave 125,952 ns;
gemvt 65,536 / 35,584–35,840 / 25,600 ns — the same MACA b16gemv family,
same tile configs, same ~1.3–1.4 TiB/s effective bandwidth). The shim's
unfused per-call bandwidth is comparable or better (96 MiB gate/up in
67 µs = 1.43 TiB/s); it loses ~1 ms total on call count (253 vs ~145),
not on kernel efficiency.

**Decision (evidence-before-lever, per operator directive): NO GEMV lever.**
The ~10 ms/token GEMV cost is stack-independent — BP/VL pay it too and reach
29 ms/tok anyway. The only GEMV-side change in reach (fusing shim
qkv/gate_up) breaks bitwise (F-M9-5 N-sensitivity) for ≤1 ms upside.
The CP-vs-BP/VL delta lives in the F-M9-22 replay-sync tax (~13 ms/tok
unprofiled) + dispatch — vendor ticket, not a python lever. Campaign plateau
stands; files: `profile/m9cp_leg_{BP,VL}_attr.json`.

## Findings (next free numbers; F-M9-1..21 taken)

- **F-M9-22** — segmented-graph replay is synchronous per segment on this
  build: ~150–200 `hcStreamSynchronize` per decode step, median 98 µs each,
  every sync within 0–4 `hcGraphLaunch` of the previous (sync-per-segment
  granularity = 290/step). Probes (tests/m9cp_observe.py `--syncprobe`,
  `--syncprobe2`, `--syncprobe3`): 0 python-visible syncs inside any segment
  `_run()`; sync count invariant across eager-write-site variants; only
  ~9.4/step `sync_stream` + ~9.4/step `torch.cuda.synchronize` are
  python-visible → the tax sits in the ic runtime replay path
  (InfiniRT segmented-graph), NOT the eager stitch. Ticket material: batched/
  async segment replay (or whole-layer graph) — the largest single remaining
  block (17.5 ms/step traced).
- **F-M9-23** — hcTracer toolchain gotchas for future campaigns: raw trace
  `ts` AND `dur` are in NANOSECONDS (InfiniProfiler's timeline normalizes ts
  to µs); sustained-launch workloads truncate the tracer ring mid-run (the
  10-request capture held only ~292 of 1280 steps — counts stay internally
  consistent per step); some events carry pathological dur outliers that
  poison SUMS (use per-name median + trimmed sum); Windows→ssh inline pkill
  self-matches (F-M9-8d recurrence) — script-file pkill only.

## Files

- NEW `tests/m9cp_evalscope_observe.sh` — the AutoHelix observe driver
  (evalscope CP-leg; takeover pkill script-file form; sanity gates; `##autohelix`
  emission; M9CP_TRACE=1 V-trace mode)
- NEW `tests/m9cp_observe.py` — in-process diagnostic probe (phase walls,
  `--syncprobe`/`--syncprobe2`/`--syncprobe3` sync decomposition)
- MODIFIED `vendored_vllm/m9_captured_paged.py` — the two accepted levers
  (cumulative diff vs pre-campaign `b62e7718`: L-roll + L-appbatch)
- `profile/m9cp_attribution.json`, `profile/m9cp_stream_attr.json`,
  `profile/autohelix_request.json` — attribution + rank evidence
- `tracer_out_cp/<ts>/raw/m9cp-*.json` + `m9cp_window.json` — raw/window
  traces (diagnostic only; never gated)
- Campaign ledger (session-local): `soft_harness/ledger.jsonl`, `iter-1.md`,
  `iter-2.md`, `STATUS.md`, `baseline.json`, `baseline-trace.jsonl`,
  `observations.jsonl`

## Freeze discipline (plan §6.3)

The kept tree change is the cumulative decoder diff above (pre-campaign base
`b62e7718` → accepted `8ba7812a`; snapshot `/tmp/m9cp_revert_base/` and
`/tmp/m9cp_iter1_accepted.py` on tj-112). If the human ship decision keeps it,
cut a new manifest under `snapshots/` per the M7 flow (rollback base stays
`v2026.12.09-shim-v3-m9` + this diff).

## Verdict

Clean campaign: 2 accepted source levers, 0 parity breaks, −6.9% decode p50
(41.55 → 38.68). The 28.98 target is blocked by vendor floors, now precisely
quantified: GEMV kernel floor (Ask 1, known) + the NEW per-segment replay
sync tax (F-M9-22, largest single block). Next moves are vendor tickets, not
python levers.
