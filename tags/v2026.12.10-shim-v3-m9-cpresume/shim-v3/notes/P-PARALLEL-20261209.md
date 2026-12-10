# REQUEST-PARALLEL (P>1) THROUGHPUT LEG — BP / VL / CP-B, Qwen3-8B paged campaign

**Date:** 2026-12-09 · **Host:** tj-112 · **Tree:** shim-v3 · **Milestone:** M9, P-parallel addendum
**Question:** what does request-level concurrency (P>1) buy each paged arm — BP (InfiniLM native paged), VL (vendored mars vLLM), CP (shim captured paged) — on the fiducial workload (GSM8K-200 local, general_qa, LIMIT=10, max_tokens 128, temperature 0, greedy)?

## What ran

- Driver `tests/run_p_parallel.sh` (new): for P in {4, 8}, for leg in {BP, VL, CP-B}, sequential;
  ports BP 8812 / VL 8813 / CP-B 8814; `pkill -9 -f eval_8b_server` before every leg;
  BP env `INFINILM_MARS_GEMM_BACKEND=infiniops`, `INFINILM_MARS_PAGED_CACHE_BACKEND=native`
  (F-M9-8a fix, REQUIRED), `HCCL_SOCKET_IFNAME=eth0`; cards 0–3 only.
- **Concurrency knob: `--eval-batch-size $P`** — evalscope 1.14.1 has NO `--parallel` flag
  (F-M9-19e); `--eval-batch-size N` is the prediction ThreadPoolExecutor `max_workers`
  (evaluator.py:358), i.e. the request dispatch concurrency. Same dataset/template/limits
  as every fiducial leg.
- BP server patched (`tests/eval_8b_server_infinilm_paged.py`, backup `.bak-par`):
  `EVAL_PAGED_MAX_BATCH` env (default **1**) → `PagedKVCacheConfig(max_batch_size=...)`;
  recorded in the latency JSON `engine_args`. Default behavior identical (P legs ran with
  the default 1 — see F-M9-19a for why true engine batching was not wired).
- VL server unchanged (per scope). CP-B server NEW: `tests/eval_8b_server_paged_batched.py`
  (`EVAL_PAGED_CONC`, default 4) — gm83-proven interleave with dynamic admission/release.

## Headline table — per leg × P (10 reqs × 128 tok each, 1280 tok total, 626 prompt tok)

Fiducial P=1 rows from `notes/EVALSCOPE-PAGED-8B-20261209.md` (same host/tree/workload).

| leg × P | effective_parallel | decode ms/tok p50 | p90 | mean | e2e s/req (p50) | tok/s total | errors |
|---|---|---|---|---|---|---|---|
| BP × P1 (fiducial) | 1 | 29.07 | 31.11 | 29.61 | 3.79 | 33.8 ¹ | 0 |
| **BP × P4** | **1 (serialized)** | **28.71** | 29.06 | 28.76 | 3.69 | 34.7 ¹ | 0 |
| **BP × P8** | **1 (serialized)** | **28.80** | 28.93 | 28.78 | 3.69 | 34.7 ¹ | 0 |
| VL × P1 (fiducial) | 1 | 28.98 | 29.30 | 29.01 | 3.75 | 34.1 ¹ | 0 |
| **VL × P4** | **1 (serialized)** | **28.94** | 30.35 | 29.07 | 3.76 | 34.1 ¹ | 0 |
| **VL × P8** | **1 (serialized)** | **29.83** | 31.92 | 29.74 | 3.84 | 33.3 ¹ | 0 |
| CP × P1 (fiducial) | 1 | 41.84 | 63.90 ² | 45.28 | 6.09 | 21.0 ³ | 0 |
| **CP-B × P4** | **3.6 (real, occ mean)** | **185.24 ⁴** | 215.86 | 174.64 | 24.04 | **20.0** ⁴ | 0 |
| **CP-B × P8** | **6.8 (real, occ mean)** | **378.06 ⁴** | 385.65 | 319.94 | 49.68 | **20.8** ³ | 0 |

¹ tok/s = 1280 / Σ(per-request server e2e) ("engine-busy"; evalscope wall incl. client
overhead: BP 58 s, VL 59 s every P → 22.1 / 21.7 tok/s). CP-B tok/s = 1280 / server
serving window (exact): 63.9 s at P4, 61.6 s at P8. CP P1 = 1280 / (10 × 6.09 s).
² CP P1 p90 is the cold first request (warmup), not variance.
⁴ CP-B ms/tok p50/p90/mean are **under load**: per-request decode wall / steps, which
scales ~linearly with occupancy (see next table). CP-B e2e mean: 23.0 s (P4), 42.0 s (P8).

### CP-B interleave detail (per-step device cost vs occupancy)

| run | occupancy hist (steps) | mean occ | step device ms (mean per req) | per-req ms/tok under load | vs fiducial CP 41.84 |
|---|---|---|---|---|---|
| CP-B × P4 | {4: 1024, 2: 256} | 3.6 | 42.5–48.4 | 179–216 | ×4.3–5.2 |
| CP-B × P8 | {8: 1024, 2: 256} | 6.8 | 42.3–42.9 (batch of 8) | 378–386 | ×9.0–9.2 |

Per-step device time is **flat vs occupancy** (~42–48 ms ≈ the 41.84 fiducial) — the
interleave replays the same captured B=1 graph per active request per step and the device
work does not fuse. Per-request latency scales ~linearly with occupancy (exactly: at P8,
decode_wall 49.36 s / 128 steps = 385.6 ms/tok = 8 × 42.6 ms × ~1.13 sweep overhead).
Scheduling is clean lockstep: with max_tokens=128 on every request, admissions form
batches (10 reqs at P4 → {4,4,2}; at P8 → {8,2} — the last 2 dispatch client-side after
the first wave drains). Occupancy histogram matches batch arithmetic exactly. 0 errors.

## Findings

- **F-M9-19a (BP API): `InferEngine.generate()` is a uniform-shape static batch only.**
  It accepts `[B, T]` (`IL/python/infinilm/infer_engine.py:583`) but: one scalar
  `initial_seqlen` for all rows; `position_ids = list(range(...)) * batch_size` (shared);
  uniform `max_blocks_per_batch` block tables; **EOS stop is guarded
  `initial_batch_size == 1`** (`infer_engine.py:587,792`). Real variable-length eval
  traffic cannot batch without left-padding corruption (no attention-mask surface; a
  shared `prompt_position_ids` axis cannot express per-row pads). Honest fallback per
  scope: concurrent HTTP + per-request lock → engine executes P requests strictly
  serially → **effective_parallel=1**, measured anyway (rows above: flat). `EVAL_PAGED_
  MAX_BATCH` env added for future engine-level admission; default 1 keeps fiducial
  behavior byte-identical (backup `tests/eval_8b_server_infinilm_paged.py.bak-par`).
- **F-M9-19b (VL shell): the offline-API HTTP shell cannot express P>1.**
  `eval_8b_server_vllm.py` = single-threaded `HTTPServer` + one lock around synchronous
  `LLM.generate([prompt])` → vLLM's native continuous batching never engages (n=1 prompt
  per call, requests fully serialized at the socket). Measured: flat across P (VL P8
  +2.9% on the host probe estimate = noise). VL P>1 with real gains needs the server to
  collect concurrent prompts into list-mode `LLM.generate([...])` (or run the async
  engine / OpenAI service stack) — **out of this leg's scope (no server change)**, so the
  serialized numbers stand as the arm's honest P>1 result.
- **F-M9-19c (CP-B): gm83 interleave is CORRECT but throughput-neutral — it is an SLA
  lever, not a throughput lever.** New server proves real P>1 (occupancy mean 3.6 / 6.8,
  dynamic admission/release, 0 errors, outputs consistent solo-vs-concurrent and
  like-for-like with arm CP predictions — coherent mid-CoT reasoning, BLEU/Rouge 0.0 =
  the known 128-token budget artifact, fair null like every fiducial leg). Per-step
  device cost flat vs occupancy (42–48 ms); per-request latency ×occupancy (185/378
  ms/tok; e2e 6.09 s → 24 s → 49.7 s); **total tok/s flat ~20–21 across P ∈ {1,4,8}** —
  request-level interleave without kernel-level batch fusion cannot raise throughput on a
  single GPU, it only shares the same serialized device time across more concurrent
  requests. True P>1 throughput gains on this build need batch fusion: BP uniform-shape
  batching (blocked by F-M9-19a padding corruption), vLLM list-mode/continuous batching
  (blocked by F-M9-19b shell), or a captured batched-B decoder (new capture work).
- **F-M9-19d (platform, ic thread-local): device calls from a non-build thread corrupt
  generation silently.** First CP-B draft ran the decode loop in a spawned worker thread
  (HTTP threads doing parse only): outputs became garbage in ALL requests including solo
  ("The capital of France is" → token soup) and in-region timings inflated ~1000×; moving
  the loop to the MAIN build thread (HTTPServer in a helper thread) fixed both
  completely. The ic context is thread-local AND bound at build time — a lock is NOT
  enough; the decode loop must run in the build thread. gm83/CP-servers' "single
  decode loop" rule is stricter than it reads.
- **F-M9-19e (tooling): evalscope 1.14.1 has no `--parallel`; use `--eval-batch-size`.**
  Verified against the installed package (prediction dispatch ThreadPoolExecutor
  `max_workers=self.task_config.eval_batch_size`). Driver records it in
  `artifacts/m9/p_par_summary_*.json`.
- **F-M9-19f (driver hygiene, F-M9-8d recurrence): vLLM legs orphan
  `VLLM::EngineCore` / `VLLM::Worker_TP*` children that survive the parent kill** (they
  match neither `eval_8b_server` patterns nor any other cleanup) and keep holding the
  GPU. This session it RECURRED at scale: lead's VL-TP4 leg left 5 orphans squatting
  cards 0–3 (~56 GiB on card 0), which OOM'd the first CP-B smoke attempt AND collided
  with this leg's card allocation. `run_p_parallel.sh` now: (1) records the server's
  process tree (`collect_tree`) BEFORE killing the parent, kills recorded children
  explicitly; (2) `pkill -9 -f 'VLLM::'` belt-and-braces after every leg and at script
  end. Same line needed in every vLLM-leg driver.
- **F-M9-19g (measurement honesty): validate self-reported latencies against handler-side
  e2e wall before believing exotic platform explanations.** The 1000× "ms/tok" values
  that triggered a clock-warp investigation were a harness arithmetic bug (ms value
  multiplied by 1000 a second time at reporting). The handler-thread e2e wall —
  cross-checked against curl-observed wall — was sane throughout and localized the bug
  in minutes. All final CP-B timing is single-clock (handler thread), with the decode
  loop contributing counts only; `decode_step_log` keeps raw [occupancy, step_ms].

## Files created / changed

Changed:
- `tests/eval_8b_server_infinilm_paged.py` — `EVAL_PAGED_MAX_BATCH` env (default 1,
  behavior identical), recorded in `engine_args`; header comment documents the API
  finding. Backup: `tests/eval_8b_server_infinilm_paged.py.bak-par`.

Created:
- `tests/eval_8b_server_paged_batched.py` — arm CP-B batched server (gm83 interleave,
  `EVAL_PAGED_CONC` default 4, main-thread decode loop, ThreadingHTTPServer parse-only
  handler threads, per-request + per-step-occupancy latency JSON).
- `tests/run_p_parallel.sh` — P∈{4,8} × BP/VL/CP-B driver (ports 8812–8814,
  `--eval-batch-size` dispatch, VLLM:: orphan hygiene per F-M9-19f).
- `artifacts/m9/es_bp_parallel_P{4,8}.json`, `es_vl_parallel_P{4,8}.json`,
  `es_cp_parallel_P{4,8}.json` — latency JSONs (CP-B includes per_request records,
  decode_step_log, occupancy_hist, serving window).
- `artifacts/m9/p_par_summary_{BP,VL,CPB}_P{4,8}.json` — per-run wall + knob record.
- `workdir/{BP,VL,CPB}_P{4,8}/` — full evalscope reports (general_qa.json + report.html
  + predictions; predictions coherent mid-CoT, BLEU/Rouge 0.0 = known budget artifact).
- `logs/m9/p_par_driver.log`, `logs/m9/p_par_{BP,VL,CPB}_P{4,8}{,_server}.log`.
- `notes/P-PARALLEL-20261209.md` — this record.

## Exact re-run commands

```bash
ssh tj-112
cd /private/zenghua/worktrees-xstream-20261207/shim-v3
pgrep -fa eval_8b_server && pkill -9 -f eval_8b_server      # clean GPU first
pkill -9 -f 'VLLM::' 2>/dev/null                            # F-M9-19f orphan sweep
# all six legs (P in {4,8} x BP,VL,CP-B), sequential, ~25 min:
nohup bash tests/run_p_parallel.sh > logs/m9/p_par_driver.log 2>&1 &
# selections: PS="8" LEGS="CPB" nohup bash tests/run_p_parallel.sh ... ; same for LEGS="BP VL"
# watch: grep -a '=== \|latency JSON\|wall=' logs/m9/p_par_driver.log
# CP-B smoke (corruption check): bash /tmp/smoke_cpb.sh   (solo vs 4-concurrent text match)
```

## Verdict

**P>1 as deployed buys ZERO throughput on all three arms — and the campaign now knows
exactly why, per arm.** BP and VL serving shells serialize (effective_parallel=1, flat
28.7–29.8 ms/tok across P); CP-B achieves REAL concurrency (occupancy 3.6–6.8, correct
outputs, 0 errors) but total tok/s stays ~20–21 because the captured B=1 decode graph
never fuses — per-request latency pays the full occupancy multiplier instead
(41.84 → 185 → 378 ms/tok). The shim captured path remains the only paged implementation
that is correct AND concurrency-safe on this build; the next real throughput lever is
kernel-level batch fusion (captured batched-B decoder or exposed vLLM continuous
batching), not request-level interleave.
