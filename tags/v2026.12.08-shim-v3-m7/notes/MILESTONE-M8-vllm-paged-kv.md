# MILESTONE M8 — vLLM model.py on the shim tier + InfiniLM paged KV cache

Status: PLANNED (spec created 2026-12-08, post-tag `v2026.12.08-shim-v3-m7`)
Parent campaign: shim-v3 · Predecessors: M7 closed, L1–L5 closed, M4-continued
(static-capture) BLOCKED by vendor coexistence — this milestone is the
rank-2 un-block path (paged-KV), deferred since the M7 spec.

## 1. Goal (one sentence)

Run the vendored vLLM `model_executor/models/qwen3.py` model code on the shim's
infinicore tier, with the KV cache owned and served by **InfiniLM's native
paged KV machinery** (PagedKVCacheConfig + paged attention), so multi-request
serving (P>1, block sharing, prefix reuse, variable lengths) works without the
static-KV arena and without re-entering the M4-continued vendor blocker.

## 2. Fact base (verified 2026-12-08, pod tj-yklw)

- **Prior art (static path)**: `vendored_vllm/` already contains
  `vllm_compat.py` (vLLM-shaped components — VllmConfig, QKVParallelLinear,
  RowParallelLinear, RMSNorm, get_rope, Attention, LogitsProcessor,
  ParallelLMHead, PP/distributed stubs — all backed by shim/infinicore) and
  `vllm_qwen3_model.py` (vLLM v0.30.0 qwen3.py vendored + adapted, HF weights,
  PP4 across 4 mars cards, `bench_vllmshim.py` runner). That path currently
  runs on the **shim static tier** — no paged KV.
- **vLLM on pod**: `/opt/conda/.../vllm` (vendored mars build). `import vllm`
  works in the campaign-server env (HPCC_PATH=/opt/hpcc required; libmpi gap
  only hits the bare import path).
- **InfiniLM paged machinery** (csrc, NOT exposed to python):
  `cache::PagedKVCacheConfig` (kv_cache.hpp:38, `num_blocks()`), engine
  `PagedCompiler` (paged_compiler.{hpp,cpp}), `piecewise_prefill_compiler`
  (paged prefill path), attention backends `flash_attn.cpp`,
  `paged_attn.cpp`, `static_attn.cpp` under
  `csrc/layers/attention/backends/`. Python engine
  `infinilm/infer_engine.py` toggles `enable_paged_attn =
  isinstance(cache_config, PagedKVCacheConfig)` — the engine python layer is
  the driver; paged decode/prefill kernels are compiled engine-side.
- **infinicore python binding exposes NO paged symbols**
  (`dir(_infinicore)` filter for paged/block/cache/flash = empty) — the paged
  service is engine-internal, reachable only through the infinilm engine
  interface (or a new vendor-exposed ic op, see option B).
- **Shim state**: static-KV `CapturedStaticDecoder` (M3 arena) + L4b captured
  pre_attn segments + L4c captured tail; the L3 execution-order contract and
  the vendor findings (in-graph dynamic indexing banned, ic context
  thread-local, capture-before-prefill corruption, hcPytorch graph pool vs
  ic hc_memory coexistence) all carry over.
- **Frozen baseline**: tag `v2026.12.08-shim-v3-m7` (verified reproducible).

## 3. Integration plan (DECIDED 2026-12-08: Option A)

### Option A (SELECTED) — engine-tethered: vendored vLLM model inside the infinilm engine
Drive `infinilm.infer_engine` with `cache_type="paged"` and replace its model
construction with the vendored `vllm_qwen3_model.py` (shim-facade-backed).
The engine's PagedCompiler compiles the model against IL-owned paged blocks;
the shim tier executes ops; IL executes paged attention kernels.
- Extension point to establish: engine must accept an externally-built model
  object (python) and route its ops through the shim facade + PagedCompiler.
  Feasibility probe first (`P1`): does `infer_engine` construct models
  through a registry/entry that can be monkey-patched or parameterized
  without C++ changes?
- If the engine hard-requires its own model classes → minimal IL patch
  (model-interface shim) + vendor ticket; keep the patch exported as a
  `.patch` file in the worktree (IL has no git on pod; record as worktree
  branch like the tag flow).

### Option B (vendor track, NOT on the critical path) — expose paged ops via infinicore binding
Vendor ticket (same channel as linear_packed/L5): expose
`paged_attention` + block-table management as ic ops in the infinicore python
binding. Then the shim runs paged attention directly (no engine). File the
ticket during P1 so the vendor lead time overlaps, but M8 executes on A.

### Option C (stretch, DECIDED 2026-12-08: TP not PP) — TP4
Multi-card stretch is **tensor parallel** (TP4), not pipeline parallel:
tensor-parallel keeps the paged KV blocks replicated/sharded per the IL
paged design (IL prod baseline is InfiniLM TP4 — the 82±2 ms/tok 32B band),
and the vendored shim already carries the vLLM TP component shapes
(QKVParallelLinear/RowParallelLinear/VocabParallelEmbedding). The prior
vendored PP4 plumbing is parked. TP4 shares the cards' paged attention via
IL's distributed layer (`csrc/engine/distributed/communication_group`),
gated behind G-M8-3 to avoid debugging two axes at once.

## 4. Deliverables

1. **D1 — integration probe** (`notes/M8-probe.md` + `tests/m8_probe_*.py`):
   infer_engine extension-point analysis + minimal run of ONE vendored-vLLM
   layer against IL paged blocks; go/no-go on option A vs B.
2. **D2 — paged shim runner** (`tests/m8_vllm_paged.py`, extending
   `bench_vllmshim.py`): vendored vLLM qwen3.py + IL paged KV, single card,
   Qwen3-8B (36L) first; 0.6B (28L) as the fast iteration scale.
3. **D3 — correctness gates** (see §5): paged==static shim bitwise per layer,
   shim-vs-native-HF greedy parity, multi-request block-sharing correctness.
4. **D4 — perf record**: ms/tok decode vs the frozen static numbers
   (0.6B 12.9; 8B 25.8) and vs InfiniLM native paged (57.8 ms/tok incl
   prefill at 8B, CAMPAIGN-8B); hcTracer diff at 0.6B.
5. **D5 — milestone doc**: `README-M8.md` + RESULT.md addendum; vendor
   tickets filed for anything binding-side.

## 5. Gates

- **G-M8-1 (paged==static, bitwise)**: per-layer K/V and logits from the
  vendored vLLM model under IL paged KV == the shim static path, bf16 bitwise,
  same prompt + greedy, single request. (Analogous to G-M3 static==dynamic.)
- **G-M8-2 (native-HF parity)**: greedy token stream vs native torch+HF:
  full bitwise at 0.6B; at 8B bitwise OR the documented near-tie class
  (F-M5a-2) with matching text semantics vs the CAMPAIGN-8B record.
- **G-M8-3 (multi-request)**: P=4 concurrent requests with a shared prompt
  prefix: block sharing active (block-table evidence from IL), outputs ==
  single-request outputs per request (each request's continuation is
  prefix-identical), no cross-request corruption (per-request logits
  fingerprint match).
- **G-M8-4 (perf)**: 0.6B decode wall <= 12.9 ms/tok +10% (paged overhead
  budget) and 8B <= 28.4 ms/tok +10%; if paged attention regresses beyond
  budget, record and rank the gap (tracer) before optimizing.
- **G-M8-5 (stretch, TP4)**: 4-card TP4 run of the vendored model on paged KV
  (tensor-parallel sharding via the vendored vLLM TP components + IL's
  distributed communication group), logits parity vs single card greedy, and
  per-rank paged block-table consistency. PP4 is explicitly parked.

## 6. Known risks (carried facts)

1. **hcPytorch graph-pool vs ic hc_memory coexistence** (M4-continued): if the
   paged path engages torch-side captured segments on a shared card, the NaN
   class may reappear. Mitigation: ic-only execution first (vendored model on
   shim facade = all-ic ops), defer any torch captured segments; keep the
   L3 execution-order contract.
2. **In-graph dynamic indexing banned** (L4b finding): paged block tables
   must be updated EAGERLY (host) or via IL-owned device tables — never via
   in-graph device-indexed writes on this vendor build.
3. **Engine extension point may not exist** (option A feasibility): probe P1
   decides; vendor ticket for IL engine "external model injection" if needed.
4. **libmpi/HPCC_PATH env fragility**: use the campaign-server env pattern
   (HPCC_PATH=/opt/hpcc) for all vllm imports.
5. **Scale discipline**: 0.6B first (fast parity loops), then 8B; 32B single
   card does not fit paged+overhead — defer.

## 7. Non-goals

torch.compile/piecewise CUDA-graph capture of the vLLM model (post-G-M8-4
stretch, gated on the coexistence blocker); MoE models (30B-A3B) — separate
milestone; quantized KV (fp8) — record vendor capability only; multi-node.

## 8. Success criterion (milestone-level)

Qwen3-8B single card: vendored vLLM qwen3.py + InfiniLM paged KV passes
G-M8-1/2/3 at full parity (or documented near-tie class) and G-M8-4 within
budget — i.e. the shim stack serves concurrent requests with paged KV at
static-path speed, unlocking the serving features the static arena cannot
express (block sharing, variable lengths, P>1). Stretch: the same stack at
TP4 (not PP) with parity vs single card.
