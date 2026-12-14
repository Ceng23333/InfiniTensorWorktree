# PLAN — M9: paged-path perf — ic GEMM integration, captured paged decode, three-arm paged-KV campaign (2026-12-09, tj-112)

> Successor to M8 (CORRECTNESS COMPLETE, all parity gates pass at 0.6B + 8B).
> Basis: shim-v3 post-M8 tree (bridge-tier paged path, 159/201 ms/tok at 0.6B/8B).
> Frozen predecessor tag: `v2026.12.08-shim-v3-m7` (M8 work is post-tag — P0 pins the M8 state first).
> Parent campaign: shim-v3. Carried findings: F-M8-P1-1..6, L3 execution-order contract, L4a/b/c capture playbook.

## 0. Goal (one sentence)

Bring the M8 paged-KV path to static-path speed by fixing ic-linear (F-M8-P1-4),
re-capturing the paged decode per the L4 playbook, and then running the
three-arm paged-KV campaign (InfiniLM native vs vendored vLLM vs shim) that the
static arena could never express — P>1, block sharing, prefix reuse, variable lengths.

## Reference numbers (from the frozen record)

| Path | 0.6B ms/tok | 8B ms/tok | note |
|---|---|---|---|
| shim static captured (L4b/L4c) | 12.9 | 25.7–25.8 | full bitwise; G-M4-3 PASS |
| InfiniLM native paged | 24.2 (incl prefill) | 57.8 (incl prefill) / 40.53 (I128 O128) | CAMPAIGN-8B / IO8B |
| native HF eager | 86–96 (I/O campaign A arm) | — | reference |
| shim paged, bridge tier (M8 as-is) | 159 | 201 | eager, no capture, bridge GEMMs |

Budget line: G-M8-4 wanted 0.6B <= 14.2 / 8B <= 28.4 (+10% over static captured).
M9's perf target is exactly that budget, met on the paged path.

## Phase P0 — pin M8 state + pre-GEMM functional campaign (half session)

| # | Step | Artifact |
|---|---|---|
| 1 | md5 manifest of the post-M8 tree → rollback base for every M9 mutation | `snapshots/shim-v3-m8.manifest.md5` |
| 2 | Minimal three-arm FUNCTIONAL campaign (correctness record, not a perf verdict): arms A=native HF eager, B=InfiniLM native paged engine, C=shim paged bridge-tier. W1: I=128 O=128 P=1; W2: P=4 shared-prefix. Verify outputs, block-table evidence, CoW counts, per-request continuation == solo | `artifacts/pregemm/camp_pregemm_{w1,w2}.json` |
| 3 | Perf numbers recorded but labeled NON-VERDICT (bridge tier is the known-crippled leg) | same files |
| 4 | Serving pattern discipline: per-request decoder rebuild (capture-before-prefill + reset re-prefill corrupts — M8 ledger) | noted in README-M9 |

Freeze P0 outputs as the pre-GEMM baseline so P4's post-GEMM campaign has a clean before/after.

## Phase P1 — F-M8-P1-4 diagnosis + fix (the critical-path lever)

Fact: ic linear on foreign buffers partially writes — nondeterministic column
truncation at N>1024 boundaries; the shim re-routed to bridge-torch GEMMs (correct, slow).

| # | Step | Artifact |
|---|---|---|
| 1 | Standalone repro harness (no model): ic linear over foreign buffers, N sweep 512→8192 x K sweep 512→8192, bf16+fp32; column-diff heatmap vs fp32 reference; 100-trial same-process determinism bracket + cross-process | `tests/m9_iclinear_matrix.py`, `artifacts/m9_iclinear_matrix.json` |
| 2 | Hypothesis ladder, cheapest first: H1 tiling/boundary bug at N>1024 (vendor internal); H2 stride/packing confusion (F-M1-1/F-M1-2 class — shim already materializes non-contiguous operands for matmul, port that); H3 foreign-region registration gap (buffer not `foreign_register_region`'d → partial visibility); H4 stream attach missing (foreign_stream contract) | probe scripts `tests/m9_probe_*.py` |
| 3 | Decision: if a shim-side workaround passes the matrix (materialize/contiguous, or re-route through `matmul_` (K,N) — the L2-proven fast path, 0.0198 vs 0.0345 ms per GEMV) → LAND SHIM-SIDE, no vendor ticket on the critical path. Else: vendor ticket with repro + keep bridge fallback, escalate lead time | `README-M9.md` finding F-M9-1 |
| 4 | Gate G-M9-1: differential matrix PASS — 0 column truncation across the sweep, worst rel err <= the `matmul_` baseline (rel ~2–3e-3), 100/100 deterministic same-process | `artifacts/m9_g_m9_1.json` |

Escape hatch: if only the vendor can fix it, record and skip to P2-alternative
(qkv via `matmul_` per-projection instead of a fused linear — 7 matmul_ calls/layer
at ~0.02 ms each is ~5.2 ms/tok device at 0.6B, acceptable as a first step).

## Phase P2 — ic GEMM integration on the paged path

| # | Step | Artifact |
|---|---|---|
| 1 | Swap `vendored_vllm/vllm_compat_v3.py` linear path from bridge-torch to ic (`matmul_` (K,N) orientation, L2 facts; `linear_` only where torch semantics are required) — keep F-M8-P1-3 `.clone()` barriers at EVERY shim→torch boundary, systematic | `vendored_vllm/vllm_compat_v3.py` (backup `.bak-M9`) |
| 2 | Re-run M8 bitwise gates at 0.6B AND 8B — all must stay green | `artifacts/m9_gm81/82/83_{06b,8b}.json` |
| 3 | Gate G-M9-2 (regression): kv_bitwise=True, argmax 8/8, stream parity unchanged; E0 clean; P=4 sharing + CoW unchanged | `artifacts/m9_g_m9_2.json` |
| 4 | Perf checkpoint: eager-paged band after ic GEMMs (expect a large drop from 159/201; record the delta and the remaining eager-launch residual) | `artifacts/m9_perf_eager_paged.json` |

## Phase P3 — capture the paged decode (L4 playbook on the vendored model)

L3 contract carries over verbatim: proj_li after mlp_{li-1} in stream order (or
fused across the boundary); rope between proj and append, never hoisted across
layers; in-graph dynamic indexing BANNED (L4b finding) → paged block tables
updated EAGERLY on host or via IL-owned device tables — never in-graph writes.

| # | Step | Artifact |
|---|---|---|
| 1 | L4b pattern: rope (per-head norm + fused rotate) into captured `pre_attn_{li}` torch segments; KV append stays EAGER first (L4b precedent — in-graph index writes corrupt on this build; paged append is a new surface, treat as guilty until proven capture-safe) | `vendored_vllm/vllm_qwen3_model_v3.py` (backup `.bak-M9`) |
| 2 | L4c pattern: tail (final norm + lm_head) as captured ic segment; QKV fused GEMV stays opt-in OFF (forks at 0.6B — fused-N tiling changes K-accumulation order) | same file |
| 3 | Static rope state staged at capture (L4a pattern: cached weight views, `_sin_neg` fixed buffer) | same file |
| 4 | Capture-before-prefill hazard: capture AFTER first prefill or rebuild decoder per request (M8 serving finding); verify paged append + block-table growth do not alias captured buffers (F-M8-P1-6 discipline: arena bound FIRST, before any torch allocation) | probe `tests/m9_capture_probe.py` |
| 5 | Gate G-M9-3: G-M8-1/2/3 bitwise re-run on the CAPTURED path, 0.6B + 8B — kv bitwise, stream parity, P=4 sharing parity all unchanged | `artifacts/m9_g_m9_3.json` |
| 6 | Gate G-M9-4 (perf): 0.6B <= 14.2 ms/tok, 8B <= 28.4 ms/tok single-request decode; hcTracer diff vs the M7 trace to attribute what remains | `artifacts/m9_g_m9_4.json`, `tracer_out_m9_*` |

Fallback: if paged append/attn cannot be captured safely on this build, keep
append+attn eager (L4b shape) and capture proj+mlp+rope+tail only — the M7
arithmetic says the launch+sync block (~19.4 ms/tok at 0.6B) is what capture
removes; re-measure and re-rank if the budget is missed.

## Phase P4 — three-arm paged-KV campaign (the milestone headline record)

Same shape as CAMPAIGN-8B / CAMPAIGN-IO8B / EVALSCOPE-8B so numbers compare 1:1
with the frozen static-path records.

| Arm | Definition |
|---|---|
| A | native HF eager (reference) |
| B | InfiniLM native paged (engine, PagedKVCacheConfig) |
| C | shim paged, captured (post-P3) |

| Workload | What it decides |
|---|---|
| W1 I=128 O=128 P=1 latency (primary, 8B) | headline ms/tok vs frozen 96.51 / 40.53 / 25.82 |
| W2 P=4 shared-prefix (8B) | block sharing + CoW evidence, per-request parity vs solo, no cross-request corruption — the features only the paged path can express |
| W3 evalscope N=10 latency | the eval-server record; per-request decoder rebuild pattern |
| W4 O=512 long-output (optional) | throughput/length scaling |
| secondary scale 0.6B | hcTracer attribution leg |

Success criterion: C within +10% of the static captured band at 8B single-request
(G-M9-4 numbers hold under campaign conditions), AND the P=4 leg demonstrates
block sharing/CoW with zero cross-request corruption — i.e. the shim stack now
serves what the static arena could not, at static-path speed.

Deliverables: `artifacts/camp9b_*.json`, `EVALSCOPE-PAGED-8B-2026121x.md`,
`README-M9.md` + RESULT.md addendum, findings ledger F-M9-*,
freeze + tag `v2026.12.xx-shim-v3-m9` (manifest + tarball + published copy, M7 flow).

## Phase P5 — stretch: TP4 (G-M8-5, parked)

Only after P4 lands within budget: 4-card TP4 of the vendored model on paged KV
via the vendored vLLM TP components + IL communication_group; logits parity vs
single card; per-rank block-table consistency. PP4 stays parked. Debugging two
axes at once is explicitly out.

## Risks / carried facts

1. **F-M8-P1-4 may be vendor-internal** (H1) — then the vendor ticket gates perf;
   the `matmul_` per-projection escape hatch keeps M9 moving without the fused path.
2. **Capture on the paged path is a new surface** — dynamic block tables, variable
   lengths; the L3 contract + no-in-graph-indexing rule are the guardrails, eager
   append is the fallback.
3. **F-M8-P1-5**: cross-context bitwise is unattainable — gates stay same-state
   bitwise + argmax/near-tie class (F-M5a-2 for the 32B-class forks; 8B forks at
   near-ties are recorded, not chased).
4. **F-M8-P1-3 staleness**: every new shim→torch view in P2/P3 gets a clone barrier;
   no exceptions, systematic.
5. **F-M8-P1-6**: shim arena bound FIRST, before any torch allocation, in every new runner.
6. **F-M8-P1-1**: never call `get_kv_cache()` before worker LOAD jobs drain.
7. **F-M8-P1-2**: block_size % 256 == 0 for the flash-attn backend — keep in all configs.
8. Teardown noise: results-before-exit discipline stays.
9. Budget: W3 uses per-request decoder rebuild (capture-before-prefill corrupts).

## Execution order & dependencies

P0 → P1 → P2 → P3 → P4 → (P5). P1 is the critical path; P0 is independent of P1
and can interleave with it (P0's campaign uses the bridge tier, untouched by P1 probes
run in separate processes). No tree mutation before the P0 manifest exists.
