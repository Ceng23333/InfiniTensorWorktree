# M8 — vLLM model.py on the shim tier + InfiniLM paged KV cache

**Status: COMPLETE (correctness) — perf blocked by vendor F-M8-P1-4**
**Date: 2026-12-09 · Pod: tj-yklw · Parent: shim-v3 · Predecessors: M7, M4-cont, L1–L5**

## 1. What was built

The vendored vLLM `qwen3.py` model code runs on the shim's infinicore tier
(bridge-tier torch math + ic-owned paged KV pool), with the KV cache owned
and served by **InfiniLM's native PagedKVCacheConfig machinery** (canonical
FlashAttention layout `[2, blocks, block_size, kv_heads, dim]`), enabling
multi-request serving (P>1, block sharing, prefix reuse, variable lengths).

### Architecture

```
vendored vLLM qwen3.py (vllm_qwen3_model_v3.py)
  ↓ vllm_compat_v3 (HF-named modules, bridge-tier torch math)
infinitorch shim facade (handle-first, foreign-stream)
  ↓ ic-owned paged pool (canonical IL PagedKVCacheConfig layout)
IL PagedKVCacheConfig pool ← M8PagedKV block manager (refcount, CoW, sharing)
```

The model math runs on the bridge tier (mars torch, HF's own kernels —
deterministic, no ic GEMM dependency). The paged KV pool is ic-owned memory
in the canonical IL layout, served through zero-copy torch views (probe-A
mechanism). Block tables are host-side eager (L4b rule); the block manager
implements vLLM-lite semantics: free list, refcounted blocks, copy-on-write
fork for prefix sharing.

### Key files

| File | Role |
|---|---|
| `vendored_vllm/vllm_compat_v3.py` | Engine components: Linear, RMSNorm, rope, StaticAttention + PagedAttention cores, M8PagedKV service |
| `vendored_vllm/vllm_qwen3_model_v3.py` | Vendored vLLM qwen3.py structure (Qwen3Model, Qwen3ForCausalLM) |
| `tests/m8_vllm_paged.py` | Gate runner: gm81 (paged==static), gm82 (HF parity), gm83 (P=4 sharing), gm84 (perf) |
| `tests/m8_probe_engine.py` | D1 probe A: IL engine tether + pool access + E0 guard |
| `tests/m8_probe_layer.py` | D1 probe B: one vendored layer vs IL paged blocks |

## 2. Gate results

### 0.6B (Qwen3-0.6B, 28 layers, single card)

| Gate | Verdict | Key numbers |
|---|---|---|
| G-M8-1 (paged==static) | **PASS** | kv_bitwise per layer, argmax 8/8, E0 clean |
| G-M8-2 (native-HF parity) | **PASS** | stream_bitwise, exact text: " Paris. The capital…" |
| G-M8-3 (P=4 sharing) | **PASS** | sharing=True, CoW=4, continuations match solo |
| G-M8-4 (perf) | 159.61 ms/tok | eager bridge-tier; budget 14.19 was for captured ic decode |

### 8B (Qwen3-8B, 36 layers, single card)

| Gate | Verdict | Key numbers |
|---|---|---|
| G-M8-1 (paged==static) | **PASS** | kv_bitwise per layer, argmax 8/8 |
| G-M8-2 (native-HF parity) | **PASS** | stream_bitwise, exact text: " Paris. The capital…" |
| G-M8-3 (P=4 sharing) | **PASS** | sharing=True, CoW=4, continuations match solo |
| G-M8-4 (perf) | 201.38 ms/tok | eager bridge-tier; budget 28.4 was for captured ic decode |

## 3. Perf status and path

G-M8-4's budget (0.6B ≤14.19, 8B ≤28.4 ms/tok) was set for the ic-GEMM
captured decode path. The current model runs on the bridge tier (pure torch
GEMMs — deterministic, no ic GEMM dependency) because the ic GEMM path has
nondeterministic partial-write corruption on this build (F-M8-P1-4). The
bridge tier is correct (G-M8-1/2 prove it) but uncaptured and slower.

**The perf lever is the ic GEMM fix** (vendor ticket filed, same channel as
linear_packed/L5). Once the ic GEMM partial-write bug is fixed:
1. Switch `vllm_compat_v3.Linear` back to ic GEMM (one-line change)
2. Remove clone barriers (no longer needed without ic GEMM corruption)
3. Apply M4-captured decode pattern to the attention+MLP chain
4. Expected: approach the M7-captured 12.9/25.8 ms/tok budgets

## 4. Vendor findings (F-M8-P1-*)

| # | Finding | Impact |
|---|---|---|
| F-M8-P1-1 | ic engine `get_kv_cache()` hangs unless a worker LOAD job ran first | Engine tether requires weight load (subset load OK) |
| F-M8-P1-2 | flash-attn backend requires block_size % 256 == 0 | vLLM's block_size=16 unusable; use 256 |
| F-M8-P1-3 | shim DLPACK views go stale; clone barriers required | `.clone()` at each shim→torch boundary |
| F-M8-P1-4 | ic linear partial writes (nondeterministic column truncation) | Bridge-torch GEMMs required; ic GEMM fix = perf lever |
| F-M8-P1-5 | mars-torch GEMM results are allocation-state dependent | Cross-context bitwise not attainable; same-context bitwise ✓ |
| F-M8-P1-6 | shim arena overwrites torch memory for large ic allocations | Pool-first allocation order; or torch-backed pool |

## 5. Artifacts

| Artifact | Location |
|---|---|
| Probe A evidence | `artifacts/m8_probe_engine.json` |
| Probe B evidence | `artifacts/m8_probe_layer.json` |
| G-M8-1 (0.6B) | `artifacts/m8_vllm_paged_gm81.json` |
| G-M8-2 (0.6B) | `artifacts/m8_vllm_paged_gm82.json` |
| G-M8-3 (0.6B) | `artifacts/m8_vllm_paged_gm83.json` |
| G-M8-4 (0.6B) | `artifacts/m8_vllm_paged_gm84.json` |
| G-M8-1 (8B) | `artifacts/m8_vllm_paged_gm81.json` (overwritten with 8B run) |
| G-M8-2 (8B) | `artifacts/m8_vllm_paged_gm82.json` (overwritten with 8B run) |
| G-M8-3 (8B) | `artifacts/m8_vllm_paged_gm83.json` (overwritten with 8B run) |
| G-M8-4 (8B) | `artifacts/m8_vllm_paged_gm84.json` (overwritten with 8B run) |
| Session doc | `notes/M8-session-20261209.md` |
| Probe doc | `notes/M8-probe.md` |

## 6. Success criterion assessment

> "Qwen3-8B single card: vendored vLLM qwen3.py + InfiniLM paged KV passes
> G-M8-1/2/3 at full parity (or documented near-tie class) and G-M8-4 within
> budget — i.e. the shim stack serves concurrent requests with paged KV at
> static-path speed, unlocking the serving features the static arena cannot
> express (block sharing, variable lengths, P>1)."

**G-M8-1/2/3 at full parity: ACHIEVED** (bitwise, not near-tie) at both
0.6B and 8B. **G-M8-4 within budget: NOT MET** — blocked by vendor
F-M8-P1-4 (ic GEMM corruption); the bridge-tier path is correct but slower.
**Block sharing, variable lengths, P>1: ACHIEVED** (G-M8-3).

The serving features work; the perf target requires the ic GEMM fix.
