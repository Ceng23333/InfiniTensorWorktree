# PLAN - InfiniLM adaptation of the int8 Qwen3-235B-A22B (Path 2 execution), tj-189, 2026-12-04

takeover-5 "lead". Builds on: `SURVEY-235B-paths.md` (Path 2 = experts-only W8A8), `QUANT-235B-REPORT.md` (int8 checkpoint,
**quant gate PASS**), `PLAN-resume-tj189.md` / commit `27a3a17` (the TP4 graph-replay fix). Target: InfiniLM serving the int8 235B
correctly and deterministically, then the Mooncake gate against the established baseline **vLLM 0.30 TP8 int8 = 176.9 out-tok/s
on the 148-request window @16k** (promotion bar >= 0.50 => InfiniLM needs **>= 88.5 out-tok/s** on that window).

## 0. Ground truth (verified 2026-12-04 on tj-189; `t9_recon_int8plan*.sh`)

| # | Fact | Consequence |
|---|---|---|
| G1 | Checkpoint `/private/zenghua/Qwen_Qwen3-235B-A22B-Instruct-2507-int8/`: 36,096 expert `weight` int8 [out,in] + `weight_scale` fp32 [out,1]; attention/router/norms/embeddings BF16; `quantization_config` compressed-tensors W8A8 (dynamic per-token activations). Loads in vLLM TP8 in 6 min; 7/10 greedy identical to BF16. | The weights are settled; no further quantization work unless W5 finds an accuracy problem. |
| G2 | **`hpcc_outplace_fused_experts` already takes `use_int8_w8a8`, `w1_scale`, `w2_scale`** (26-arg schema) and dispatches int8 inside vllm_mars's own `fused_experts` path (Triton int8 on Mars: `oracle/int8.py` -> TRITON / BATCHED_TRITON; hcoplib itself exposes no int8 ops). | **No A-prime port needed for int8 MoE.** The hcop bridge (`moe_fused_dense_mars.cc`) only has to pass the flags + scales instead of hardcoded `false`/empty. |
| G3 | Triton MoE microbench (TP-shaped sizes, 128 experts, top-8, I=1536, H=4096): bf16 **1.24 ms/layer @M=8, 3.03 @M=64, 5.36 @M=2048**. int8 path errored in the probe ("expected Float but found BFloat16") - a call-convention issue (fp32 topk_weights / hidden), not a kernel absence. | 94 layers => ~50-120 ms of MoE per decode step at TP4-sized shards: decode will be graph-bound as on 30B; **prefill is the throughput question** (~0.5 s per 2048-token chunk for MoE alone). |
| G4 | InfiniLM loader: `modeling_utils.py` has int8 dtype plumbing; `fused_moe_experts.cpp` allocates `w13_weight`/`w2_weight` as bf16 Parameters (torch-backed only in A-prime mode) and registers each expert's `gate/up/down_proj.weight` as a Parameter over a **narrow view** with TP slicing on the intermediate dim (dim 0 for gate/up, dim 1 for down). `make_torch_backed_parameter` supports bf16/fp16/fp32 only. | Loader work = int8 params + `weight_scale` twins registered with the same slicing (down_proj's scale is per output channel -> **not** TP-sliced). |
| G5 | Attention paged-decode allowlist (`mha_kvcache.cc`) covers **8 local Q heads / 1 KV head** (= 235B TP8, 30B TP4). 235B **TP4 = 16 local Q heads / 1 KV head** -> not covered. | One-line extension for TP4. |
| G6 | Memory with EP disabled (each rank holds all 128 experts, intermediate dim TP-sliced): experts 227 GB int8 / tp + ~1.2-2.4 GB BF16 attention/embeddings => **TP4 ~59 GB/GPU (no room for KV), TP8 ~29.6 GB/GPU (~30 GB for KV)**. | **TP8 is the topology** - same as the vLLM int8 baseline (apples-to-apples). The survey's "TP4 int8 fits" assumed expert-count sharding; with the intermediate dim sharded it does not. |
| G7 | Harness/server cost: 30B TP4 loads ~30 s/shard (device-apply bound); 235B = 118 shards -> **~60 min per real-weight launch** at TP4/TP8. `--skip-load` costs seconds (shapes/traps only). | Iterate shapes and capture with `--skip-load`; real loads only for golden and the server (the server is itself the golden probe host). |
| G8 | 8 GPUs are needed for TP8 => the standing 30B baseline (0-3) must be stopped for 235B runs and restored after. Paged-cache init on 235B never validated (the lead's TP8 paged skip-load died at memset; the Mars fallback is in the tree). | First GPU step is a TP8 paged **skip-load** on 8 GPUs. |

## 1. Target and gates

| Gate | Criterion | Where |
|---|---|---|
| IG0 | TP8 paged skip-load forward (8 GPUs): no trap, correct shapes, memset fallback OK, KV blocks allocate | harness |
| IG1 | Real weights (server, TP8, eager): 10-prompt greedy vs the **vLLM int8 reference** (`ref-int8.json`): >= 8/10 identical, 0 garbage; also report vs BF16 | server probes |
| IG2 | Determinism: 3 consecutive 8x short-prompt probes identical; one harness b1 graph run golden (formal 3/3 optional: 3 x 60 min) | server / harness |
| IG3 | Mooncake 148-req window @16k: 0 errors, 0 traps, alive, **>= 88.5 out-tok/s** (ratio >= 0.50 vs 176.9) | gate |
| IG4 | Campaign cells (seq32s/seq32/P8/P32) vs vLLM int8 TP8 | campaign |

## 2. Work items (files, effort, risk)

| # | Item | Files | Effort | Risk |
|---|---|---|---|---|
| W1 | **MoE int8 micro-test** (no model): make `fused_experts_impl(..., use_int8_w8a8=True, w1_scale, w2_scale)` run on 1 GPU (fix the fp32/bf16 call convention), verify against a dequant reference (rel err < 1e-2), measure M=8/64/2048 at TP8 shard sizes (I=192). Decides whether int8 MoE is faster or slower than bf16 on X203. | `gates/t9_moe_int8_mt.py` (new) | 0.25 d | low |
| W2 | **Loader**: int8 expert params + scales. `fused_moe_experts.cpp`: when `model_config` says experts are int8 (new flag from `quantization_config`), allocate `w13_weight`/`w2_weight` as int8 and `w13_weight_scale` [E, 2I/tp, 1] fp32 / `w2_weight_scale` [E, H, 1] fp32; register `gate/up/down_proj.weight_scale` Parameters over narrow views with the same TP slicing as the weights (down scale unsliced). `make_torch_backed_parameter`/`to_at_dtype`: add int8. `modeling_utils.py`: key map for `w13_weight_scale`/`w2_weight_scale`; read `quantization_config` to set the flag (`INFINILM_MOE_EXPERTS_INT8=1` override for testing). | `fused_moe_experts.cpp`, `modeling_utils.py`, `aten_adaptor.hpp`, `moe_fused_dense_mars.cc` | 1 d | medium (dtype plumbing; Parameter::load with int8 source) |
| W3 | **Bridge**: `moe_fused_dense_mars.cc run()` passes `use_int8_w8a8=true`, `w1_scale=w13_scale`, `w2_scale=w2_scale` when the planned meta carries scales; keep bf16 path unchanged. Retain-for-graph applies (the op's temporaries already retained by `27a3a17`'s `result` retention; scales are persistent params). | `moe_fused_dense_mars.cc`, `moe_fused_dense.hpp` (MoeWeights gets packed scales) | 0.5 d | low |
| W4 | **Attention allowlist** 235B TP8 is covered (8 heads); add 16 for TP4 anyway (future) - optional. | `mha_kvcache.cc` | 0.1 d | low |
| W5 | **IG0 skip-load TP8** (8 GPUs, baseline stopped): `test_infer --tp 8 --enable-paged-attn --skip-load` + server `--skip-load`? Validate paged-cache init, shapes, traps. Measure KV blocks that fit (gmu-equivalent: `--num-blocks`). | harness | 0.25 d | medium (never run) |
| W6 | **IG1 real weights, eager**: server TP8 (`--tp 8 --ep 1 --moe-ep-backend disabled --enable-paged-attn --max-cache-len 16384 --num-blocks 2048 --max-batch-size 32`, `INFINILM_MARS_GEMM_BACKEND=torch_async`, hcop MoE int8) - ~60 min load; probes vs `ref-int8.json`; P32/P8; 8x probes. | server | 0.5 d (mostly load) | medium |
| W7 | **IG2 graph mode**: `--enable-graph` + `INFINI_COMPILE_MAX_SEQ=1024` + `INFINI_FA_INGRAPH=decode` + torch AR with **8 rank threads** (untested: 30B used 4). 3x 8x-probes identical; one harness b1 graph run. | server / harness | 0.5-1 d | **medium-high** (8-rank capture; Triton int8 kernels under capture) |
| W8 | **IG3/IG4 gate + campaign** vs 176.9 (vLLM int8 TP8). Restore the 30B standing state after. | gate tooling (reuse; MODEL/MODEL_NAME overridable) | 0.25 d | low |
| W9 | **Prefill lever** if IG3 < 88.5 (expected: prefill-bound like 30B): profile the 6k-token prefill step; `INFINI_MAX_NUM_BATCHED_TOKENS` 4096->8192; remove per-layer host syncs; then piecewise/compiled prefill buckets (bigger, 2-3 d). | engine | 1-3 d | high |
| **total** | | | **~4-6 d** (load-bound) | |

## 3. Sequencing and GPU budget

1. **Day 1 (CPU + 1 GPU beside the standing state)**: W1 micro-test (GPU 4, <2 GB) -> W2 + W3 + W4 code -> rebuild (2 min) -> `--skip-load`
   TP4 shape check on GPUs 4-7 (int8 params allocate, bridge passes scales, no trap) -> **decision point D1**: if the micro-test shows
   int8 MoE slower than bf16 at all M, keep bf16 weights for *compute* only if memory allowed (it does not) -> proceed anyway; int8 is
   the memory path.
2. **Day 2 (8 GPUs, standing state stopped ~3 h)**: W5 IG0 skip-load TP8 -> W6 IG1 eager real weights (~1 h load) -> probes vs
   vLLM int8 reference -> P32/P8 -> **D2**: correctness. Restore standing state.
3. **Day 3 (8 GPUs, ~3 h)**: W7 graph mode -> IG2 -> W8 gate + campaign -> **D3**: ratio vs 176.9. Restore standing state.
4. **Days 4-6**: W9 prefill lever only if D3 < 0.50; re-gate.

Every round: bundle -> facts + workstation; artifacts -> facts; never kill during load/ctx creation; stop TP8/235B servers and
drain-check before relaunching the standing state.

## 4. Risks and mitigations
- R1 Triton int8 MoE slower than bf16 on X203 -> W1 measures first; if slower, int8 still wins on memory/KV (BF16 TP8 cannot run
  16k); decode in graph is not MoE-bound at b1; prefill may need W9 regardless.
- R2 `Parameter::load` of int8 HF tensors into int8 infinicore params (the loader's dtype path) -> unit-check with one layer in
  `--skip-load` + a 1-expert manual load; fall back to int8 stored as uint8 views.
- R3 8-rank graph capture (30B used 4) -> if capture hangs (the FA-outside hang pattern), fall back to eager for IG1/IG3 and
  file capture as a follow-up; the gate can still be attempted eager (~0.3 expected) to establish the first InfiniLM 235B number.
- R4 Paged-cache init on 235B (memset fallback never validated) -> IG0 first; if it fails, `--num-blocks` down, or static cache for
  a correctness-only run.
- R5 Load time (~60 min) -> skip-load for all iteration; the server is the probe host; batch all probe sets per launch.

## 5. Acceptance
- **P5 (235B promotion) met** = IG3 ratio >= 0.50 (InfiniLM-int8 TP8 >= 88.5 out-tok/s on the 148-req window @16k, 0 errors, 0 traps)
  + IG1 (>= 8/10 vs vLLM int8 reference) + IG2 determinism. Else: the first InfiniLM 235B datapoint + the prefill lever plan.

