# M9-P3 RESULT — CAPTURED paged decoder (2026-12-09)

**Status: all correctness gates PASS (bitwise); perf gates NOT met — vendor
GEMV kernel floor, analysis below. Perf: 3.6x (0.6B) / 3.4x (8B) over the
eager-ic path.**

## What was built

`vendored_vllm/m9_captured_paged.py` — `CapturedPagedDecoder`: ports the L4b
`CapturedStaticDecoder` shape to the M8 paged service. Per decode step (T=1):

Captured through `GraphCoordinator` (ic segments via InfiniRT segmented-graph
recording; torch segments via `torch.cuda.graph`, shared graph pool):

- `ln1_{li}`   torch — input_layernorm (fp32 RMSNorm math, bitwise ==
               compat RMSNorm; ic rms_norm_ is NOT bitwise vs torch,
               probe4: 6.25e-2 max diff) -> fixed `ln1` buffer
- `proj_{li}`  ic — q/k/v ic GEMMs (`C.matmul_`, (in,out) wT weights,
               retained foreign handles) -> fixed q2/k2/v2
- `pre_attn_{li}` torch — per-head q/k RMSNorm + L4a fused rotate
               (fixed-address sin_neg written in place per step)
               -> q_rope/k_rope
- `o_{li}`     ic — o_proj GEMM + residual add into h (ic add_ bitwise ==
               torch add, probe4)
- `ln2_{li}`   torch — post_attention_layernorm -> fixed ln2 buffer
- `mlpa_{li}`  ic — gate/up GEMMs
- `act_{li}`   torch — `F.silu(gate) * up` (ic silu_and_mul_ NOT bitwise,
               probe5: 0.125) -> act buffer
- `mlpb_{li}`  ic — down GEMM + residual add
- `lnf`, `lmh` torch — final norm; logits = lnf @ lm_head.T (torch GEMM ==
               eager LogitsProcessor bitwise)

EAGER (out of the graphs), per step per layer:
- **KV append + attention.** Two reasons recorded:
  1. the standing F-L4b rule: in-graph dynamic indexing corrupts on this
     build; the block table is host-side state;
  2. **NEW (F-M9-5): the vendor GEMM is kernel-selection sensitive — the
     same QK matmul over the identical valid data at N=t_exact vs N=padded
     differs by up to ~18 (bf16, pre-softmax) on the valid columns
     (probe9). A captured attention over a padded fixed arena therefore
     CANNOT be bitwise vs the eager paged path** (tried, measured, rejected:
     stream forked at step 1 with margin 1.5). The L4b template could
     capture its attention because its arena was static-contiguous.

`step()` = eager embed + cos/sin/sin_neg staging + 226 segment replays +
lean eager attention + ONE `_ictx.sync_stream()` + one
`torch.cuda.synchronize()` at the step boundary (F-M8-P1-8 qwen3.py
precedent). The host block-table gather uses `index_select` on a prebuilt
device index (one H2D per step). L3 contract respected: ln1->proj->rope->
append/attn->o->... strictly per layer, nothing hoisted across layers.

Zero changes to `vllm_qwen3_model_v3.py` / `vllm_compat_v3.py` were needed
(no .bak-M9cap required for them; the decoder is a new file). Runner
`tests/m8_vllm_paged.py` untouched (P3 runner is `tests/m9_captured_paged.py`).

## Gate table (M9_IC_GEMM=1, shim pool, dev 0)

| gate | 0.6B | 8B |
|---|---|---|
| gm81 captured-vs-eager paged: K/V bitwise + argmax | **PASS** (kv True, 8/8, logits maxdiff 0.0) | **PASS** (kv True, 8/8, logits maxdiff 0.0) |
| gm82 stream vs native HF | **PASS bitwise** (also == eager-ic baseline stream) | **PASS bitwise** (also == eager-ic baseline stream) |
| gm83 P=4 shared prefix | **PASS** (near-tie cascade documented, below) | **PASS strict** (all 4 continuations bitwise == solo, sharing active) |
| perf ms/tok (budget) | 51.9 (gate <=20: **FAIL**; eager-ic 185.5 -> 3.6x) | 66.2 (gate <=35: **FAIL**; eager-ic 228.0 -> 3.4x) |

## Near-tie log (0.6B gm83, final artifact)

- request p0 forks at step 6 — solo margin **0.0**, concurrent margin 0.0625
  (literal near-tie, F-M5a-2/F-M8-P1-5 class; the P2 evidence
  artifacts/m9/m9_gm83_margin.json shows the same fork with margin 0.0).
  Steps 7..11 diverge as cascade from that single fork. Requests p1..p3
  match solo bitwise. Sharing active (cow_events 4, sharing_events 8).
- **captured solo0 == eager control solo0, bitwise** — the fork is inherent
  to the near-tie, not capture-induced.

## Perf analysis (why the 20/35 ms gates are not reachable here)

Phase profile of one decode step (0.6B, I=128):

- 226 segment replays: 12.7 ms host (ic replay ~59us, torch replay ~47us —
  runtime launch overhead, irreducible at this segment granularity; segment
  count is forced by the L3 interleave contract: 8 segments/layer, and by
  bitwise: ic rms_norm_/silu_and_mul_ cannot replace the torch norm/act
  kernels, so ln1/ln2/act must stay torch and cannot merge across tiers)
- eager attention: ~36 ms IN STEP (isolated microbench of the same ops:
  0.35 ms/layer; in-step ~1.3 ms/layer)
- rest (embed, rope staging, begin_request, one sync): ~1 ms

Ablation (prof6): full 49.2 / append+copy only 14.2 / +gather 17.3 /
full scores 49.2 ms. Isolated-vs-in-step factor ~4x on the score ops with NO
interleave penalty on a replay+matmul pair (prof5: no penalty) => the wall
time is GPU-launch-queue backpressure: the ic GEMV kernels themselves are
~80-100 us each on this build (224 GEMVs/token ~ 30-40 ms GPU), and once the
launch queue saturates, host dispatch paces the GPU. The eager-ic baseline
pays the same GEMV GPU cost plus ~196 full host syncs/token (hence 185 ms).
=> the remaining 3.6x-to-gate gap is vendor GEMV kernel efficiency, not
capture structure. Next lever (out of P3 scope): replace/retune the GEMV
kernels or run SDPA-class attention (both break bitwise on this build).

## Near-tie log

(see gate table / near-tie section above; gm82 0.6B full bitwise, no fork)

## New findings

- **F-M9-3** (confusingly numbered here as the head-broadcast bug): pool
  slot append `pool_k[b, o] = k_view.view(KV, HD)[0]` silently writes only
  head 0 and broadcast-fills the other KV heads (torch broadcast on setitem).
  Symptom: attention garbage from layer 1 on, bitwise K/V mismatch with
  600-scale diffs. Repro: tests/m9cap_probe2.py before the fix. Fix:
  `view(1, KV, HD)[0]`.
- **F-M9-5**: vendor GEMM kernel-selection sensitivity (extends F-M8-P1-5):
  matmul results depend on N and operand stride layout even with identical
  valid data — padded captured attention is non-bitwise vs exact-shape
  eager (probes 7-9; padded softmax itself IS bitwise — probe4 — the GEMM
  is not).
- **F-M9-6**: ic `rms_norm_` is NOT bitwise vs the compat torch fp32 RMSNorm
  chain (max 6.25e-2) and ic `silu_and_mul_` is NOT bitwise vs
  `F.silu(gate)*up` (max 0.125); ic `add_`, ic `matmul_` and padded-softmax
  zero-padding ARE bitwise. This pins which ops may move into ic segments.
- **F-M9-7**: captured-path perf floor on this build is the ic GEMV kernel
  time (~80-100 us each; ~30-40 ms/token of pure GPU GEMV at 0.6B), NOT
  host dispatch (no replay/eager interleave penalty; 226 replays = 12.7 ms
  host). The eager-ic path's 185 ms is the same GPU cost plus per-Linear
  host syncs.

## Files

- NEW `vendored_vllm/m9_captured_paged.py` (CapturedPagedDecoder; no
  `.bak-M9cap` needed — new file, no pre-existing content overwritten)
- NEW `tests/m9_captured_paged.py` (stages gm81/gm82/gm83/perf;
  artifacts -> `artifacts/m9/m9cap_<stage>_<scale>.json`)
- probe/prof scripts (evidence, kept): `tests/m9cap_probe{1,2,4,5,6,7,8,9}.py`,
  `tests/m9cap_prof{1,2,3,4,5,6}.py` (note: prof1 == m9cap_prof.py naming)

## Repro commands

```
ssh tj-112 "set -a; source /private/zenghua/worktrees-xstream-20261207/env_v3.sh; set +a; cd /private/zenghua/worktrees-xstream-20261207/shim-v3 && M9_IC_GEMM=1 /opt/conda/bin/python tests/m9_captured_paged.py gm81"
# same for gm82 gm83 perf; add --model /private/zenghua/Qwen3-8B for 8B
```

## Wall time

~70 minutes of session time (implementation 15 min; debugging the
head-broadcast append bug via per-layer intermediate probes ~25 min; the
padded-capture attempt + rejection ~15 min; perf profiling ~15 min).
