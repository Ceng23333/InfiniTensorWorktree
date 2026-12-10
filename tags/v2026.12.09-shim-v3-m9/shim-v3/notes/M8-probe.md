# M8 P1 — integration probe result (D1): GO for the paged path

**Date:** 2026-12-09 (overnight session) · **Pod:** tj-yklw (idle→used, mars:0)
**Env:** `env_v3.sh` (shim-v3 PYTHONPATH + pinned IL build; `HPCC_PATH=/opt/hpcc`)
**Probes:** `tests/m8_probe_engine.py` → `artifacts/m8_probe_engine.json` ·
`tests/m8_probe_layer.py` → `artifacts/m8_probe_layer.json`

## Verdict

**GO — Option A variant (engine-tethered pool, shim-side block manager).**
An IL C++ `InferEngine` constructed with `PagedKVCacheConfig` runs in-process
with the shim-v3 facade, exposes its paged KV pool to python
(`get_kv_cache()`), and a vendored-vLLM-essence Qwen3Attention layer consumes
that pool with **bitwise** parity against the static sink (K/V placement,
prefill attention, decode attention across block boundaries). The literal-A
extension point (injecting a PYTHON model into the engine) does **not** exist
— see §3 — so M8 executes the A-variant: the engine owns/serves the pool, the
vendored model runs on the shim tier and drives IL-protocol paged metadata
(block tables / slot mappings) eagerly. The true paged-attention KERNEL stays
vendor-track (Option B ticket, §5).

## 1. Engine tether (probe A — all PASS)

| check | result |
|---|---|
| trimmed 1L config (0.6B, `m8/qwen3-0.6B-1L/`) + symlinked shards | PASS |
| IL paged engine (`PagedKVCacheConfig(32, 256)`) construct + subset load | **1.0 s** |
| E0 guard: fixed facade stream (ic matmul/rms_norm + torch glue) bitwise before engine init / after init / after pool writes | **PASS — hash `40ca1648…` stable** |
| pool exposed: `[2, 32, 256, 8, 128]` bf16 mars:0, contiguous | PASS (`get_kv_cache()`, 1 rank × 1 layer) |
| pool round-trip via shim `to_torch_view` (view maps to `cuda:0`) | **bitwise PASS** |
| cache-config facts: num_blocks 32, block_size 256, 8192 slots | PASS |

The E0 result retires the M8 risk-1 concern **for the ic-only tether shape**:
constructing the engine and writing the pool from python does NOT perturb
facade numerics. (The M4-continued blocker is about torch graph pools, which
M8 does not use — ic-only execution per the mitigation plan.)

## 2. One vendored-essence layer vs IL paged blocks (probe B — all PASS)

Real layer-0 weights of Qwen3-0.6B; facade ic ops (linear wT fast path,
rms_norm 2-D) + eager-torch glue (rope rotate-half, fp32 softmax) — the M5a
eager shape. T=300 prefill spans pool blocks [0,1]; decode at position 300.

| check | result |
|---|---|
| B1 pool slots == static K/V buffer | **bitwise** |
| B2 prefill attention output, paged == static | **bitwise (max 0.0)** |
| B3 decode attention, 301 history slots across 2 pool blocks | **bitwise (max 0.0)** |
| B4 static vs pure-torch reference (fp32-explicit norms) | not bitwise; **rel 2.6e-3, argmax_eq True** — the documented near-tie class (M5a/Gate-C′ lineage) |

## 3. Extension-point analysis (the P1 question)

The engine's model construction is **C++-side**: `csrc/models/models_registry.cpp`
(static `INFINILM_REGISTER_CAUSAL_LM_MODEL` map, `model_factory.cpp`),
instantiated inside each `RankWorker` thread (`thread_loop` →
`InfinilmModelFactory::createModel`), driven by `infer_engine.cpp` /
`rank_worker.cpp`. The python `InferEngine` is a thin wrapper over
`_infinilm.InferEngine`; there is **no python-visible model registry or
injection point** → literal-A (engine compiles the vendored python model)
requires vendor C++ changes (a python-model interface shim) — same vendor
lead-time class as Option B, with a larger surface. NOT on the M8 path.

The S1 precedent (`infini-torch-shim/shim_engine.py`, W13) already
demonstrated the duck-typed "shim-executed model in the InferEngine position"
inside the IL `ModelRunner`; M8 keeps the same architecture but on shim-v3 and
with the IL-owned paged pool replacing the facade static arena.

## 4. New vendor/build facts (ledger)

1. **F-M8-P1-1 (init handshake):** `engine.get_kv_cache()` deadlocks unless at
   least one worker LOAD job ran first — `skip_load=True` hangs forever at the
   first pool access (worker `init_done_` never observed; ~250 HPCC threads
   futex-waiting). Weight loading (subset load fine) drains init. Campaign
   legs never saw this because they always load weights.
2. **F-M8-P1-2 (block size):** the `flash-attn` paged backend rejects
   `block_size` not divisible by 256 (`ValueError: flash-attn requires a
   nonzero paged KV cache block size divisible by 256`) — vLLM's usual 16 is
   out on this build; M8 uses `block_size=256`.
3. **F-M8-P1-3 (shim view lifecycle):** shim-side tensors produced by facade
   calls (e.g. `functional.linear`'s foreign-handle output) may be MUTATED by
   subsequent calls — a tensor compared several calls later showed corruption
   (4.1 max abs) while an immediate clone stayed bitwise-stable, and
   `raw_s==raw_p` bitwise. Rule for M8 runners: **snapshot (`.clone()`) any
   facade-produced tensor whose values are compared or kept across calls.**
4. **Facade gaps for the vendored path:** ic `view` cannot split dims (3-D
   splits must go through the zero-copy torch view); `functional.linear`'s
   `weight_is_wT=False` path swaps in/out shapes — use transposed-once weights
   (`weight_is_wT=True`, the F-M5a-5 fast path); no `linear` at package level
   (`infinitorch.nn.functional.linear`).
5. **Subset load pattern:** trimmed donor engine + checkpoint symlink + key
   filter to `engine.state_dict_keyname()` + `load_state_dict(strict=False)`
   (the loader's `check_parameters` is strict on unfiltered keys).

## 5. Option-B vendor ticket (filed, not blocking)

> **Request:** expose paged attention + KV scatter as infinicore ops.
> `paged_attention(q[H,D] per token, kv_cache[2, blocks, bs, kvh, d],
> block_tables[P, nb] int32, past_kv_lengths[P] int32, total_kv_lengths[P],
> cu_seqlens, input_offsets) -> out[H,D]` (semantics of
> `csrc/layers/attention/backends/paged_attn.cpp` /
> `PagedAttentionImpl::forward` + `do_kv_cache_update`), so a python model
> can serve IL-owned paged blocks without gathering to dense.
> **Motivation:** removes the per-step dense gather (bandwidth at long ctx)
> and lets the vendor kernel serve blocks directly; unblocks in-graph paged
> decode later. Channel: same as linear_packed/L5. Priority: optimization
> track — M8 ships without it (gather attention is bitwise-parity-proven).

## 6. Decisions taken for D2

- Pool ownership: trimmed **donor engine** (1L config, subset-loaded) at 0.6B;
  at 8B either the same trick (1L of 8B ≈ 0.44 GB weights) or a full engine
  with `skip_load=False` — decided by VRAM headroom (64 GB card).
- Block manager: shim-side vLLM-style (free list, per-request block table,
  prefix sharing by block refcount, copy-on-write) updating host tables
  eagerly; L4b rule respected (never in-graph device-indexed writes).
- Attention core: the probe's shared math (facade GEMMs + torch glue), which
  is bitwise-stable across sinks — G-M8-1 compares the SAME core fed by
  static vs paged KV sources.
