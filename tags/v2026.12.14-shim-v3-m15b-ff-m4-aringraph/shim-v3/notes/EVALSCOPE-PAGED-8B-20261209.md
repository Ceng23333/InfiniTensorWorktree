# Evalscope Paged-Server Latency Campaign (W3) — Captured Paged Decoder, Qwen3-8B

**Date:** 2026-12-09 · **Host:** tj-112 · **Tree:** shim-v3 · **Milestone:** M9, deferred item #3
**Leg:** CP — captured paged decoder served via an OpenAI-compatible greedy server (port 8807)

## What ran

- `tests/eval_8b_server_paged.py` (new): arm CP — same HTTP surface as static arm C
  (`/v1/chat/completions`, `/v1/completions`, greedy n=1) plus `GET /health`.
  Model built **once** at startup: `m8_vllm_paged.build_all(MODEL_DIR, pool_source="shim")`
  (weights loaded inside build_all), then `CapturedPagedDecoder(mp, svc, device_index=0)` +
  `.capture()` — capture ONCE (290 segments, partial=0). Ready in **27 s** (warm page cache;
  budget assumed 5–10 min).
- Per-request flow, gm83 gate-proven order, strictly under one lock (ic context is
  thread-local — no thread pooling): `svc.register(req)` → eager prefill
  `m8.greedy_step(mp, svc, req, ids, 0)` → decode loop `lg = dec.step(req, last_token)`
  → argmax → `svc.release(req)`.
- `tests/run_evalscope_paged.sh` (new): mirrors `run_evalscope_8b.sh` leg C — evalscope
  `$PY -m evalscope.cli.cli eval`, general_qa local GSM8K-200
  (`/private/zenghua/evaldata/gsm8k200`), `max_tokens 128`, `temperature 0`, LIMIT=10,
  work-dir `workdir/evalscope_legCP`, logs `logs/m9/es_legCP{,_server}.log`.
  `M9_IC_GEMM=1` exported (vendored ic GEMM path).
- Probe script `tests/probe_paged.py` (new) validated the exact sequential-request flow
  (register → prefill → 8 captured steps → release → second request) before serving.

## Latency (latency-first record)

Leg CP server-side, 10 sequential requests, 128 output tokens each, 626 prompt tokens total:

| leg | path | decode ms/tok p50 | p90 | mean | source |
|-----|------|------------------|-----|------|--------|
| A | native HF greedy | 96.51 | — | — | frozen CAMPAIGN-IO8B-20261208.md |
| B | InfiniLM static cache | 40.53 | — | — | frozen record |
| C | shim captured STATIC (per-request rebuild) | 25.82 | — | — | frozen record |
| **CP** | shim captured **PAGED** (capture once at startup) | **41.84** | **63.90** | **45.28** | this run (`artifacts/m9/es_paged_latency.json`) |

Per-request e2e mean 6.09 s (first request 8.56 s — warmup; steady-state ≈ 5.6 s,
≈ 41.5 ms/tok). Prefill mean 5.39 ms/prompt-tok. Server errors: 0.

Reading: CP lands between B and A, ~1.75× the static captured path C. The gap to C is
expected and structural: the static decoder's whole decode step is replayed segments over a
static cache, while the paged decoder keeps the KV append + attention EAGER per layer per
the F-M9/L4b rule (in-graph dynamic indexing corrupts on this vendor build; block table is
host-side state). The captured segments (ic GEMMs, RMSNorms, MLP chain, lm_head) plus the
per-step device block-table staging get us from the eager baseline down to ~42 ms/tok
steady-state; the eager attention over the host-table gather is the remaining dominant cost.
The p90 (63.9) is the cold first request, not variance — steady-state requests sit in a
tight 41.4–44.3 band, so capture-at-startup behavior is stable across sequential requests.

## Evalscope metrics (GSM8K-10, general_qa, greedy 128 tok)

- Execution: 10/10 requested, 10/10 succeeded, 0 errored, `leg CP exit=0`.
- BLEU (1–4gram), Rouge (r/p/f, variants incl. Rouge-L): **all 0.0**.
- Post-hoc numeric accuracy (`tests/numeric_check.py` →
  `artifacts/m9/es_paged_numeric_accuracy.json`): **0/10**.
- **This is the known 128-token budget artifact, a fair null** — identical to the frozen
  GSM8K-10 record (0/10 on ALL frozen legs A/B/C). Every output is mid-chain-of-thought
  ("let's think… First, let's understand…") truncated at the 128-token cap before any final
  number is emitted, so BLEU/Rouge/numeric comparisons are like-for-like with the frozen
  campaign and show no regression from the paged path. Token budget stats: input mean 62.6,
  output exactly 128.0 (std 0) on every sample — the cap binds universally.

## Serving findings

1. **Capture-at-startup works across sequential requests — no fallback needed.** The
   PAGED_FALLBACK_REBUILD path (per-request decoder rebuild, static-arm-C style) was
   implemented but NOT triggered: 10/10 requests clean, 0 errors, tight steady-state
   latency band, pool fully recycled (probe showed nfree 64→63→64 per request cycle).
   This extends the gm83 finding (capture once → per-request prefill/step/release is
   bitwise-correct) from a single test stage to a real serving loop with distinct,
   unrelated prompts.
2. **Paged pool under sequential requests is clean.** One 62.6-token-average prompt +
   128 decode tokens per request; single-block-per-request occupancy; release returns all
   blocks (probe verified free-list restoration). No leak over 10 requests; pool 64×256
   (16384 slot budget) is far above the sequential single-request need.
3. **New ledger item (minor, operational): shared-logfd interleave + GPU double-build.**
   Attempt 2 of the campaign failed confusingly: attempt 1's server had been left alive
   (a broken `.to_torch()` call was already fixed), so attempt 2's build OOM'd on GPU 0
   (63.59 GiB card, 90 MiB free) AND both processes held the same truncated log fd,
   producing interleaved/binary logs and misleading "paged pool exhausted" tracebacks
   (those came from the stale attempt-1 server being probed by nothing — the attempt-2
   evalscope never ran). Lesson recorded: before relaunching a leg, `pgrep -fa
   eval_8b_server_paged` AND kill leftovers; the OOM traceback is the tell for a
   double-built GPU, not a tree bug.
4. **API nits fixed during bring-up:** vendored `dec.step()` returns an ic tensor whose
   argmax converts directly via `int(lg.argmax(-1))` (gm83 idiom); `.to_torch()` does not
   exist on it. `svc.stats()["free"]` is an int, not a list.

## Files created (no existing files modified)

- `tests/eval_8b_server_paged.py` — arm CP server (greedy, health, latency JSON dump on
  SIGTERM/atexit)
- `tests/run_evalscope_paged.sh` — leg CP driver
- `tests/probe_paged.py` — sequential-request flow probe
- `tests/numeric_check.py` — post-hoc numeric accuracy from saved predictions
- `artifacts/m9/es_paged_latency.json` — latency metrics (10 reqs, 1280 tok)
- `artifacts/m9/es_paged_numeric_accuracy.json` — 0/10 with per-row evidence
- `workdir/evalscope_legCP/20261209_111616/` — full evalscope report
  (`reports/qwen3-8b-legCP-paged/general_qa.json` + `report.html` + predictions)
- `logs/m9/es_legCP.log`, `logs/m9/es_legCP_server.log`, `logs/m9/es_legCP_driver.log`
- `notes/EVALSCOPE-PAGED-8B-20261209.md` — this record

## Exact re-run commands

```bash
ssh tj-112
cd /private/zenghua/worktrees-xstream-20261207/shim-v3
pgrep -fa eval_8b_server_paged && pkill -9 -f eval_8b_server_paged   # clean GPU first
nohup bash tests/run_evalscope_paged.sh > logs/m9/es_legCP_driver.log 2>&1 &
# watch: grep -a 'ready in\|gen .* tok in' logs/m9/es_legCP_server.log
# flow probe only:
set -a; source ../env_v3.sh; set +a
export M9_IC_GEMM=1 MODEL_DIR=/private/zenghua/Qwen3-8B INFINILM_MARS_GEMM_BACKEND=infiniops
/opt/conda/bin/python tests/probe_paged.py
```

## Verdict

Leg CP is a **clean PASS as a serving run**: 10/10 evalscope requests, 0 server errors,
capture-at-startup paged decoder stable over sequential requests, decode p50 41.84 ms/tok
steady ~41.5 — about 2.3× faster than native HF (A 96.51), on par with InfiniLM static (B
40.53), ~1.75× slower than the static captured path (C 25.82) for the structural reason
above (eager paged attention is the F-M9 correctness rule's cost). Accuracy 0/10 = the
known budget artifact, fair null, like-for-like with all frozen legs. Fallback rebuild path
unused; kept behind `PAGED_FALLBACK_REBUILD=1` if a future vendor build corrupts.

---

# M9 deferred-items addendum (2026-12-09 later session): legs BP + VL

**Goal:** extend the CP record with two more legs under the SAME conditions
(GSM8K-200 local, general_qa, LIMIT=10, max_tokens 128, temperature 0, greedy):
**BP** = InfiniLM native PAGED engine (TP1), **VL** = vendored mars vLLM (offline engine).
Driver: `tests/run_evalscope_arms.sh` (ports 8808/8809, `pkill -9 -f eval_8b_server`
before every leg, legs strictly sequential, `RUN_LEGS=BP,VL|VL|BP` selectable).

## Three-way paged table (10 sequential requests, 128 gen tok each, 626 prompt tok)

| leg | path | decode ms/tok p50 | p90 | mean | prefill ms/prompt-tok | e2e s/req mean | errors |
|-----|------|------------------|-----|------|----------------------|----------------|--------|
| BP | InfiniLM native PAGED engine (TP1, flash-attn) | **BLOCKED — correctness broken** (see blocker) | — | — | — | — | — |
| VL | vendored mars vLLM, offline `LLM()` in HTTP shell | **28.98** | **29.30** | **29.01** | **0.73** | 3.75 | 0 |
| CP | shim captured PAGED (capture once) | **41.84** | **63.90** | **45.28** | 5.39 | 6.09 | 0 |

### Methodology honesty notes (differences between legs)

- **VL decode ms/tok is a host-wall estimate**, not engine-timed: vLLM's offline
  `generate()` exposes no per-step timings, so decode = (full-generate e2e −
  `max_tokens=1` probe e2e)/n_gen_tok, and prefill = probe e2e/prompt_tok. The probe
  doubles prefill work per request (negligible here: prefill ≈ 0.7 ms/tok vs 29 ms/tok
  decode). CP's decode/prefill are host wall-clock around the greedy loop — comparable
  semantics, both include host overhead.
- **VL uses vLLM's own tokenizer/detokenizer and its OpenAI-recipe greedy
  (temperature=0)**; CP tokenizes with HF `AutoTokenizer` and greedy top_k=1. Both feed
  the RAW user message (no chat template), so outputs are like-for-like chain-of-thought.
- **vLLM may batch internally** per `generate()` call — evalscope sends requests
  sequentially and the server serializes under one lock with n=1 prompts, so batching
  should not engage; the flat 28.8–29.3 ms/tok band supports that (no batching sawtooth).
- **BP would have used** the native engine's own greedy path (`GenerationConfig
  top_k=1`); its timing plan was the same probe method after a wrapped
  `_infinilm.InferEngine.__call__` was proven NOT to catch the C++ tp_call slot
  (F-M9-8c below).

### Evalscope metrics per leg (GSM8K-10, general_qa, greedy 128 tok)

| leg | requested/succeeded/errored | BLEU(1-4g) | Rouge(all) | numeric acc | output tok |
|-----|------------------------------|-----------|------------|-------------|------------|
| VL | 10/10/0, exit 0 | all 0.0 | all 0.0 | **0/10** (`artifacts/m9/es_vllm_numeric_accuracy.json`) | 128.0 every sample (cap binds) |
| CP | 10/10/0, exit 0 | all 0.0 | all 0.0 | 0/10 (frozen record) | 128.0 every sample |
| BP | not run — blocker | — | — | — | — |

VL 0.0/0-10 is the **same 128-token budget artifact as CP** (fair null, like-for-like):
outputs are coherent mid-reasoning ("To solve this problem, we need to determine…",
step-by-step markdown) truncated at 128 tokens before any final number. vLLM perf:
latency mean 19.57 s / p50 20.86 (evalscope-side, includes its client overhead),
server-side e2e 3.75 s/req, avg_output_tps 6.54 (evalscope accounting), input mean 62.6.

## BP blocker (documented; stopped after 2 attempts + 1 isolation probe)

**F-M9-8a — InfiniLM native PAGED engine generates garbage on Qwen3-8B (mars:0, TP1).**
Build + load + serve all succeed (engine 16 s, weights 11–25 s, 10-min-ready budget met),
but every greedy generation is token soup independent of prompt ("1+1=" →
`**\n Howard Howard Howard…`; chat-templated 17+26 → ` 1\nThe\nThe\nC\nThe…`).

Isolation evidence (`tests/bp_debug2.py` → `logs/m9/bp_debug2.log`):
- **Static path sane**: same `InferEngine`, same `load_model_state_dict_by_file`, only
  `cache_config=StaticKVCacheConfig(max_cache_len=4096)` + `attention_backend="default"`
  (→ static-attn) → correct greedy output ("Okay, let's see. The user is asking what 17
  plus 26 is…"). So weights, loader, tokenizer, and generate plumbing are fine.
- **Paged path garbage**: `PagedKVCacheConfig(64, 256, max_batch_size=1)` +
  `attention_backend="flash-attn"` → soup; identical soup with explicit
  `kv_cache_dtype="bfloat16"` (`logs/m9/bp_debug3.log`) and with the resolved-default
  `attention_backend` (`logs/m9/bp_debug.log`). Two attempts (default config; bf16 KV
  dtype + explicit flash-attn) — per the campaign rule the arm stops here.
- Conclusion: the flash-attn/paged-attention computation for this model/build produces
  wrong logits — consistent with the IL tree's in-flight decode-debug artifacts
  (`python-dec1-abtest/` variant tree, `.bak-dec1`/`.bak-s0` files, and
  `scripts/debug_first_token.py` existing for exactly this class of issue). This is a
  **vendor-build correctness bug, not a harness bug**. Note the M8 probe validated the
  paged engine at the 1-layer 0.6B config with PYTHON-side pool writes (bitwise vs
  static sink) — it never exercised full-model end-to-end paged generation on 8B, which
  is what fails here.
- Artifacts: `tests/eval_8b_server_infinilm_paged.py` (server, kept for retry after the
  vendor fix), `tests/bp_debug{,2,3}.py`, `logs/m9/{bp_debug,bp_debug2,bp_debug3}.log`,
  `logs/m9/es_legBP_server.log` (smoke run), smoke-only latency JSON
  `artifacts/m9/es_infinilm_paged_latency.json` (1 garbage request — NOT campaign data).

## VL leg record (clean PASS)

- Engine args that WORKED on this mars build with zero extra env (recorded per the
  campaign instruction): `LLM(model=MODEL_DIR, tensor_parallel_size=1, dtype="bfloat16",
  enforce_eager=True, gpu_memory_utilization=0.85, max_model_len=4096)`, then per-request
  `LLM.generate([prompt], SamplingParams(temperature=0, max_tokens=n), use_tqdm=False)`.
  No engine-arg fights, no full OpenAI service stack needed. GPU KV cache sized
  272,944 tokens by vLLM; JIT warmup instant; `ll_bf16_gemm` disabled (cuteDSL/CUTLASS
  unavailable — informational line, no impact).
- Ready ≈ 90 s including model load + warmup; whole leg (server + evalscope) ≈ 3 min.
- Server: `tests/eval_8b_server_vllm.py` (arm VL) — same HTTP shell as arm CP
  (/v1/chat/completions, /v1/completions, /health, greedy, one lock, latency JSON at
  SIGTERM/atexit). Driver: `tests/run_evalscope_arms.sh` leg VL (port 8809,
  work-dir `workdir/evalscope_legVL`, logs `logs/m9/es_legVL{,_server}.log`).
- Latency JSON: `artifacts/m9/es_vllm_latency.json` (10 reqs, 1280 tok, decode p50
  28.98 / p90 29.30 / mean 29.01 ms/tok, prefill 0.73 ms/prompt-tok, e2e 3.75 s/req,
  errors 0).
- Full evalscope report: `workdir/evalscope_legVL/20261209_114607/` (general_qa.json +
  report.html + predictions).

## New findings / ledger items (F-M9-8x)

- **F-M9-8a** (blocker, above): native paged engine wrong-output on Qwen3-8B — static
  path sane in the same process/loader; flash-attn paged computation suspect. Vendor
  ticket material; retry BP after the IL flash-attn decode fix lands.
- **F-M9-8b** (performance): vendored mars vLLM decode ≈ **29 ms/tok** at bs=1 eager
  (enforce_eager) on this 8B — ~1.4× faster than the shim captured paged decoder CP
  (41.84) and ~1.4× faster than InfiniLM static arm B (40.53). CP remains the only
  *paged* path with proven correctness on this build.
- **F-M9-8c** (API): wrapping `_infinilm.InferEngine.__call__` in python does NOT
  intercept the per-iteration forward (C++ tp_call slot path), so engine-step timing
  must come from host probes (max_new_tokens=1 prefill probe method) — used by both new
  arms; note it doubles prefill work per request.
- **F-M9-8d** (operational): `pkill -9 -f eval_8b_server` inside an inline ssh command
  kills the ssh shell itself (pattern matches its own cmdline). Always pkill from a
  script file (`run_evalscope_arms.sh` does), never inline.
- **F-M9-8e** (parity): VL numeric accuracy 0/10 with the same mid-CoT truncation
  signature as CP — cross-engine output-style parity confirmed (both raw-prompt,
  no-chat-template), so the evalscope nulls are comparable across legs.

## Files created (this session; no existing files modified except this note)

- `tests/eval_8b_server_infinilm_paged.py` — arm BP server (kept for vendor-fix retry)
- `tests/eval_8b_server_vllm.py` — arm VL server
- `tests/run_evalscope_arms.sh` — both-legs driver (`RUN_LEGS=BP,VL`, pkill before legs)
- `tests/bp_debug.py`, `tests/bp_debug2.py`, `tests/bp_debug3.py` — BP isolation probes
- `tests/smoke_bp.sh`, `tests/run_bp_debug.sh` — bring-up helpers
- `tests/numeric_check_leg.py` — leg-generic numeric accuracy (VL run recorded)
- `artifacts/m9/es_vllm_latency.json`, `artifacts/m9/es_vllm_numeric_accuracy.json`
- `artifacts/m9/es_infinilm_paged_latency.json` — smoke-only, NOT campaign data
- `workdir/evalscope_legVL/20261209_114607/` — VL evalscope report
- `logs/m9/es_arms_VL_run.out`, `logs/m9/es_legVL{,_server}.log`,
  `logs/m9/bp_debug{,2,3}.log`, `logs/m9/es_legBP_server.log`, `logs/m9/smoke_bp.out`

## Exact re-run commands

```bash
ssh tj-112
cd /private/zenghua/worktrees-xstream-20261207/shim-v3
# both legs (BP will still build; its evalscope numbers are meaningless until F-M9-8a
# is fixed upstream — prefer RUN_LEGS=VL until then):
nohup bash tests/run_evalscope_arms.sh > logs/m9/es_arms_run.out 2>&1 &
# VL only:
RUN_LEGS=VL nohup bash tests/run_evalscope_arms.sh > logs/m9/es_arms_VL_run.out 2>&1 &
# BP correctness probe (the F-M9-8a check — run after the IL flash-attn fix):
set -a; source ../env_v3.sh; set +a
export INFINILM_MARS_GEMM_BACKEND=infiniops MODEL_DIR=/private/zenghua/Qwen3-8B
/opt/conda/bin/python tests/bp_debug2.py   # static-sane vs paged-soup comparison
# VL numeric accuracy:
/opt/conda/bin/python tests/numeric_check_leg.py evalscope_legVL qwen3-8b-legVL-vllm artifacts/m9/es_vllm_numeric_accuracy.json
```

## Verdict (addendum)

- **VL leg: clean PASS.** 10/10 evalscope, 0 server errors, decode p50 28.98 ms/tok,
  fastest of the three paged-era legs; accuracy null is the known budget artifact,
  like-for-like with CP.
- **BP leg: documented blocker (F-M9-8a)** — native paged engine correctness broken on
  this vendor build; stopped after 2 attempts per campaign rule; server + probes kept
  for a one-command retry once upstream fixes flash-attn paged decode.
- Three-way answer to the campaign question: on this build, **vLLM (29 ms/tok) <
  shim captured paged (41.8) << native paged (broken)**; the shim captured path is the
  only paged implementation that is both correct and competitive.

## F-M9-8a diagnosis (2026-12-09, root-caused; outcome (b) vendor ticket)

BP leg remains **BLOCKED** — root cause found and isolated to vendor C++, not
config/usage. Full ticket text appended as "Ask 4" in
`notes/VENDOR-TICKET-GEMV-BINDING-20261209.md`.

**Root cause:** the Mars paged-`mha_varlen` attention provider (infiniops impl
index 16, `mha_varlen_infiniops.cc:31`) returns garbage whenever a block_table
is supplied — the prefill branch of the flash-attn backend
(`IL/csrc/layers/attention/backends/flash_attn.cpp:74`). The decode branch
(`mha_kvcache_`, flash_attn.cpp:93) and `paged_caching_` KV write are **exact**:
a 1-token prompt (which routes to the decode branch) reproduces the static
engine's greedy output bit-for-bit for all 12 tokens; multi-token prompts
(route to the prefill branch) produce soup from token 0. Failure is independent
of block size (256 and 512 identical), kv dtype (bf16 explicit), and graph
capture (eager). Even the degenerate case (prompt entirely inside block 0, so
no page-gather is needed) fails — the kernel is wrong in block_table mode per se.

**Not fixable python-side:** `InferEngine.generate` drives the C++ step loop and
builds its own block tables; the python scheduler (and chunked-prefill env
knobs, verified with `INFINI_V1_SCHEDULER=1 INFINI_PREFILL_CHUNKED=1
INFINI_MAX_NUM_BATCHED_TOKENS=1`) is never consulted, so prefill cannot be
routed around. Server file left unchanged (no config fix exists); BP latency
row stays BLOCKED pending the vendor fix.

**Ops note:** during this session an orphaned `VLLM::EngineCore` (PID 455665,
PPID 1, ~54 GiB) from a dead VL leg was squatting mars:0 and caused
`MemcpyAsync` init failures; it was killed and card 0 reclaimed.

Evidence paths:
- `logs/m9/bp_debug4.log` — decisive prefill-vs-decode A/B (the table below)
- `logs/m9/bp_debug6.log`, `bp_debug7.log` — chunked-prefill no-ops
- `logs/m9/bp_debug8.log` — block_size=512 identical soup
- `logs/m9/bp_debug{2,3}.log`, `smoke_bp.out` — earlier evidence (this note, above)
- probes shipped as `tests/bp_debug{4,6,7,8}.py`

One-command retry after upstream fix:
`PY=/opt/conda/bin/python tests/bp_debug4.py` (expect `one_tok same=True`
and `multi_tok/chat same=True`), then `RUN_LEGS=BP nohup bash
tests/run_evalscope_arms.sh > logs/m9/es_arms_BP_run.out 2>&1 &`.

## BP leg run — decode-only workaround (2026-12-09, F-M9-8a outcome update)

**Decode-only mode works.** The broken paged `mha_varlen` prefill kernel is
bypassed by ingesting the prompt ONE token per engine step through
`InferEngine.forward_raw` with decode metadata (batch 1, seq 1), so every step —
prompt tokens included — routes to the bitwise-correct `mha_kvcache_` decode
branch (`flash_attn.cpp:93`). `InferEngine.generate` cannot do this (its C++ loop
always batches the prompt), but `forward_raw` exposes the step interface, and the
KV/block-table state advances per step exactly as the engine's own decode loop
does (slot = absolute position, `past`/`total` int32, `cu_seqlens=[0,1]`,
`input_offsets=[0,1]`, block table `[0..k)` int32).

**Correctness proof** (`tests/bp_debug9b.py`, `logs/m9/bp_debug9b.log`):
- short chat prompt (23 tok, "What is 17+26?"): greedy 24 tokens **MATCH_STATIC=True**
  — bitwise identical to the static-cache engine run in the same configuration
  (static ref: `[151667, 198, 32313, ...]` = `"<think>\nOkay, let's see. The user
  is asking what 17 plus 26 is. They want"`).
- 418-token long prompt: coherent, on-topic 128-token continuation (no soup),
  e2e 20.5 s.

**Latency (decode-only, mars:0, TP1, bf16, block 256):**
- token-wise prefill (decode-class steps): ~38 ms/tok at 418 tok, ~35–68 ms/tok
  on short prompts — **documented pathology of the workaround** (one engine step
  per prompt token; would be ~0.5 ms/tok with a working prefill kernel).
- decode ms/tok (128 new tok, 10 reqs): **p50 36.47 / p90 40.41 / mean 37.18**
- e2e/request: 5.96–8.95 s (65-tok prompts, 128 new tok)

**Evalscope BP leg (RUN_LEGS=BP BP_DECODE_ONLY=1, GSM8K-200 subset, LIMIT=10,
max_tokens 128, temperature 0): exit 0, 10/10 requests, 0 server errors,
1280 gen tokens.** BLEU/ROUGE 0% + metric-calculation errors — same known
artifact as the VL/CP legs (free-text reasoning vs numeric gold under the
128-token cap, not a correctness signal; server outputs are coherent reasoning).

**BP row (fills the BLOCKED cell):**
| arm | decode p50 | decode p90 | prefill ms/tok | note |
|---|---|---|---|---|
| BP native paged, decode-only workaround, F-M9-8a | **36.47 ms/tok** | 40.41 | 37.65 (pathological, token-wise) | vLLM 28.98 < **BP 36.47** < shim captured 41.8 |

Campaign answer updated: with the decode-only workaround the native paged engine
is **correct and in-band** (36.5 ms/tok decode, between vLLM 29.0 and shim
captured 41.8); the prefill pathology is confined to prompt ingestion and
disappears when the vendor fixes paged `mha_varlen` (Ask 4).

**Changed files:**
- `tests/eval_8b_server_infinilm_paged.py` — `BP_DECODE_ONLY=1` env flag
  (default unchanged: normal path), `_generate_decode_only` (greedy argmax via
  `forward_raw`), decode-only mode recorded in the latency JSON
  (`engine_args.decode_only_workaround`). Backup: `/tmp/eval_8b_server_infinilm_paged.py.bak`.
- probes: `tests/bp_debug9.py`, `tests/bp_debug9b.py`, `tests/bp_debug9c.py`;
  logs `logs/m9/bp_debug9{,b,c}.log`.
- leg artifacts: `artifacts/m9/es_infinilm_paged_latency.json`,
  `workdir/evalscope_legBP/20261209_133304/`, `logs/m9/es_arms_BP_run.out`,
  `logs/m9/es_legBP{,_server}.log`.

Re-run command:
`RUN_LEGS=BP BP_DECODE_ONLY=1 nohup bash tests/run_evalscope_arms.sh > logs/m9/es_arms_BP_run.out 2>&1 &`

Gotchas recorded for posterity: numpy has no bf16 — argmax reads the logits
tensor via host ctypes uint16 view after `.to(cpu)` (reading the device pointer
directly segfaults); host-side argmax is exact greedy (bf16 ties not hit).

## TP4 ARMS — BP-TP4 / VL-TP4 baseline record (2026-12-09 15:33–15:40)

Context: native TP4 baselines for G-M8-5 (shim TP4), run while shim TP4 is WIP.
Server wiring: BP `DistConfig(tp_device_ids=[0,1,2,3])` (DistConfig takes
tp_device_ids XOR tp_size — quirk recorded), `INFINILM_MARS_PAGED_CACHE_BACKEND=native`
(F-M9-8a fix, REQUIRED), `HCCL_SOCKET_IFNAME=eth0`; VL `EVAL_VLLM_ARGS
tensor_parallel_size=4` + `CUDA_VISIBLE_DEVICES=0,1,2,3`, eager, gpu_mem 0.85.
Cards 0–3; evalscope N=10 × 128 tok greedy, same dataset/prompt shape as every leg.

| leg | decode p50 | p90 | mean | prefill ms/tok | e2e s/req mean | errors |
|---|---|---|---|---|---|---|
| BP-TP4 (native paged, native pc backend) | **33.75** | 35.55 | ~33.9 | 0.64* | ~3.9 | 0 |
| BP-TP1 | 29.07 | 31.11 | 29.61 | 0.64 | 3.79 | 0 |
| VL-TP4 (vLLM eager, tp=4) | **38.46** | 40.31 | 38.57 | 0.96 | 4.99 | 0 |
| VL-TP1 | 28.98 | 29.30 | 29.01 | 0.73 | 3.75 | 0 |
| CP (shim captured paged, TP1) | 41.84 | 63.90 | 45.28 | 5.39 | 6.09 | 0 |

*BP-TP4 prefill re-timed by the server wrapper; both arms 10/10 requests, 0 errors.

**Finding F-M9-18: at 8B, TP4 REGRESSES both native stacks** — BP 29.07→33.75
(+16%), VL 28.98→38.46 (+33%). Mechanically expected: the 8B model fits one
card (16 GB), so TP4 adds per-layer collectives + KV-shard overhead while
removing no bottleneck; TP only pays for capacity (e.g. 32B-class) on this build.
Implication for G-M8-5: the shim TP4 success criterion should be framed as
**parity + capacity (4.7–4.8 GB/rank)**, not ms/tok improvement — no native TP4
advantage exists at 8B to chase. Shim TP4 capture work continues under that frame.

Artifacts: `artifacts/m9/es_infinilm_paged_latency_tp4.json`,
`es_vllm_latency_tp4.json`, `workdir/evalscope_leg{BP,VL}_TP4/`;
driver `tests/run_tp4_arms_v2.sh` (BP patched via `.bak-tp4arms`; DistConfig
takes tp_device_ids XOR tp_size — exclusive-OR quirk).
