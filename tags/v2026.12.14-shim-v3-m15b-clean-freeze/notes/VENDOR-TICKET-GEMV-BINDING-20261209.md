# VENDOR TICKET — ic GEMV kernel floor + distributed/linear_packed binding exposure (2026-12-09, tj-112)

Campaign: shim-v3 · Evidence: notes/README-M9.md (F-M9-1..7), notes/M9-P3-RESULT.md,
notes/P5-TP4-FEASIBILITY.md, artifacts/m9/ · Predecessor tickets: L2 (linear_packed,
hcGetDevice caching, hc_memory teardown F-3)

Three asks, one channel. All are binding/kernel-side; none require shim design
changes — the shim tier is blocked on each by the same class: engine-internal or
C++-only capability with no python surface.

## Ask 1 — GEMV/GEMM kernel efficiency (perf blocker, F-M9-7)

The captured shim paged decoder is bound by **ic GEMV kernel GPU time**: ~80–100 µs
per small-GEMV launch × ~224 launches/token ≈ 30–40 ms/tok device floor
(0.6B 51.9 / 8B 66.2 ms/tok captured; host dispatch is NOT the gap — measured,
F-M9-7). The M7/L2 trace diff showed the native engine's GEMV path (b16gemvt,
transposed, packed weights) runs the same shapes at ~4× lower per-GEMV latency
(1.03 vs 6.01 ms/tok total at 0.6B).

Asks:
1. Expose `linear_packed` (and the weight-packing API) in the infinicore python
   binding — engine-internal today (L2 finding).
2. Or: improve the b16gemvn small-GEMV path (DRAM-latency-bound at K=1024:
   ~200 GB/s effective vs ~1.6 TB/s on lm_head; kernel/orientation selection is
   the lever — the engine's b16gemvt orientation is not reachable from
   `matmul_` (B=(K,N) required) nor `linear_` (slower, fixed-overhead path)).

Impact: closes the shim-vs-native paged gap (66 → ~30 ms/tok band at 8B) and the
0.6B budget (51.9 → sub-15). Repro: `tests/m9cap_perf*.py`, `artifacts/m9/m9cap_perf_*.json`,
L2 bench `artifacts/postfix/l2c_linear_bench.json`.

## Ask 2 — expose infinicore op::distributed in the python binding (TP4 enabler)

The C++ design exists and is capture-aware:
`csrc/infinicore/{include,src}/ops/distributed/` — `allgather/allgatherv(_many)/
allreduce/reduce_scatter/send_recv` over `infinicclComm_t` (infiniccl, pinned IC
subrepo; lineage precedent `v2026.11.03-qy-lmhead-tp-nccl`,
`PIN_IC_INFINICCL=960ecca6…`). `AllReduce::is_device_graph_capture_safe()`
exists explicitly.

Asks: expose in `_infinicore` — (a) communicator init
(`infinicclCommInitRank` + unique-id exchange), (b) `allgather` / `allreduce` /
`reduce_scatter` / `send_recv` as python ops, (c) the capture-safety flag.
Currently zero distributed symbols in `_infinicore`; no `infinicore.distributed`
module. Needed for shim-tier TP4 (G-M8-5); full design note:
`notes/P5-TP4-FEASIBILITY.md`.

## Ask 3 — ic op parity / kernel-selection stability (correctness-adjacent)

Two vendor behaviors constrain captured-shard design; both documented with
probes:
1. **Kernel-selection sensitivity (F-M9-5)**: identical valid QK data through the
   same GEMM at N=t_exact vs N=padded differs up to ~18 (bf16, pre-softmax) —
   kernel selection changes results on valid columns. Ask: a bit-stable GEMM
   path (or a documented exact-shape kernel guarantee) so padded captured
   attention can be bitwise-proven.
2. **ic rms_norm_ / silu_and_mul_ not bitwise vs torch reference math**
   (6.25e-2 / 0.125; probe4/probe5 in M9-P3-RESULT.md). Ask: bitwise-parity
   mode for the fused norm/activation kernels (the static path proved bitwise
   parity is attainable for add_/matmul_/embedding_).

## Priority

Ask 1 unblocks the M9 perf budget (highest); Ask 2 unblocks G-M8-5 (TP4);
Ask 3 removes the eager-attention constraint that costs ~10 ms/tok at 0.6B
in the captured decoder. All three are independent.

## Ask 4 — native paged engine correctness on Qwen3-8B (F-M9-8a)

**Symptom.** Native IL `InferEngine` (Qwen3-8B, mars:0, TP1, bf16), paged cache
(`PagedKVCacheConfig` + flash-attn backend, `enable_graph_compiling=False`):
greedy output is token soup from the **first generated token**. Static cache →
correct. Stable across `kv_cache_dtype="bfloat16"`, block_size 256 and 512.

**Narrowing (probes `tests/bp_debug{4,6,7,8}.py`, logs `logs/m9/bp_debug{4,6,7,8}.log`).**

Decisive A/B on prompt length (block_size=256, identical weights/greedy config):

| prompt | path taken | result |
|---|---|---|
| 1 token (`"Hello"`) | decode branch `mha_kvcache_` (flash_attn.cpp:93) | **exactly matches static engine, all 12 tokens** |
| 4 tokens (`"1+1="`) / 23-token chat | prefill branch `mha_varlen_` (flash_attn.cpp:74) | **garbage from token 0** (`Howard Howard…`, `1 The The…`; static gives `2, 2+2=4…` / `think Okay, let's see…`) |

With a 1-token prompt, `is_prefill` is false (flash_attn.cpp:50:
`seq_len == total_sequence_lengths->shape()[0]`), so the whole pipeline —
`paged_caching_` (line 113) writing K/V into paged blocks, block-table
construction, `mha_kvcache_` gather with the same block tables — is proven
**exact**. Everything downstream of the prefill branch is correct.

The failing component is therefore the **paged `mha_varlen` provider on Mars**:
`infinicore::op::mha_varlen_` with 4-D paged K/V + `block_table`, invoked from
`csrc/layers/attention/backends/flash_attn.cpp:74` (prefill). Kernel-side:
`csrc/infinicore/src/ops/multi_head_attention_varlen/mha_varlen_infiniops.cc` —
Mars selects infiniops implementation **index 16** (line 31,
`implementation_index_for_device`); paged input passes the `is_supported` gate
(k 4-D, block_table int32, `k->size(1) % 256 == 0`, cu_seqlens int32 — engine
supplies exactly this). Note the trivial failure case: batch=1, prompt T<256
⇒ every K/V element lives in block 0 at offset == position, so a
contiguous-read kernel would be *correct* here — yet output is soup. The mars
paged-varlen kernel is wrong even in the degenerate single-block/no-gather case
(mask, scale, layout, or cu_seqlens handling), not merely in page-gathering.

Ruled out:
- block size: 256 and 512 both fail identically (`bp_debug8.log`).
- kv dtype: explicit `bfloat16` (bp_debug3).
- scheduler/metadata construction: same metadata feeds the decode branch, which
  is exact; `InferEngine.generate` builds block tables itself
  (`python/infinilm/infer_engine.py`, `generate()`).
- graph capture: `enable_graph_compiling=False` (eager) throughout.
- alternate backend: `paged-attn` backend is removed upstream
  (`parse_attention_backend` throws); `default`+paged resolves to flash-attn.
- chunked prefill routing (`INFINI_V1_SCHEDULER=1 INFINI_PREFILL_CHUNKED=1
  INFINI_MAX_NUM_BATCHED_TOKENS=1`, bp_debug7): no effect — `InferEngine.generate`
  drives the C++ loop directly and never consults the python scheduler, so the
  prefill branch cannot be routed around from python.

**Ask.** Fix (or gate + document) the Mars paged `mha_varlen` provider
(impl index 16) for block_table mode with GQA (32 q / 8 kv heads, head_dim 128,
bf16). Minimal repro without the model: any `mha_varlen` call with
`block_table=[[0]]`, single sequence `cu_seqlens=[0,S]`, K/V lives entirely in
block 0 — compare against the same call with contiguous 3-D K/V
(`block_table=None`); outputs disagree (soup observed end-to-end; op is not
python-bound so the A/B must be done in C++ — `bind_mha_varlen` exists in
`csrc/infinicore/src/pybind11/ops/mha_varlen.hpp` but is never called from
`pybind11/ops.hpp::bind`).

Workaround available to us: none python-side (see chunked-prefill bullet).
Impact: blocks the BP evalscope leg (F-M9-8a BLOCKED cell); shim captured paged
path is unaffected and stays the only correct paged implementation on Mars.

Evidence: `logs/m9/bp_debug4.log` (A/B table above), `bp_debug6/7.log`
(scheduler-knob no-ops), `bp_debug8.log` (block 512), `bp_debug{2,3}.log`
(earlier static/paged + kv dtype), `smoke_bp.out` (server-level soup).
