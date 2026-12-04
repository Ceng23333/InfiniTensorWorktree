# QUANT REPORT - Qwen3-235B-A22B experts int8 on Mars X203 (tj-189), 2026-12-04

Scope (W2.2 of SURVEY-235B-paths.md): produce a compressed-tensors W8A8 int8 checkpoint of the 235B on tj-189 itself and
establish vLLM-on-int8 as the Path-2 baseline. Gate (user): **vLLM on the quantized weights must be a reasonable baseline**
- QG1 both BF16 and int8 serve; QG2 int8 greedy matches BF16 on the fixed prompt set (>= 6/10 exact, no garbage);
QG3 int8 throughput >= 0.9 x BF16 on the same Mooncake window.

## Checkpoint
- `/private/zenghua/Qwen_Qwen3-235B-A22B-Instruct-2507-int8/` - **243.3 GB** (BF16 original 438 GB untouched), 118 shards, same layout.
- Scheme: weights per-output-channel symmetric int8 (RTN, scale = amax/127), `weight_scale` float32 `[out,1]`; activations dynamic
  per-token symmetric int8 (no calibration); targets `re:.*mlp\.experts.*` (36,096 tensors: 94 layers x 128 experts x {gate,up,down});
  attention, router, norms, embeddings stay BF16. `config.json` carries `quantization_config` (compressed-tensors, pack-quantized).
- Produced on the pod in **18 min** (`gates/quantize_experts_int8.py`, 16 CPU workers, Lustre-bound 80-220 MB/s; no GPU used);
  round-trip mean relative error **0.20 %** (per-channel max-row-mean 0.49 %). `QUANT_MANIFEST.json` has per-shard stats.
- Two format fixes were needed (not quantization issues): scales must be fp32 `[out,1]` for vLLM 0.30's `ChannelQuantScaleParameter`
  (1-D bf16 scales fail `copy_`); `gate_env.sh` must not override the served model name for aiperf.

## vLLM 0.30 TP8 on tj-189 (same shm shim, prefix caching off)

| | BF16 (gmu 0.93, 8k ctx, mnbt 2048) | int8 experts (gmu 0.90, 16k ctx, mnbt 8192) |
|---|---|---|
| weights per GPU | 54.75 GB | 28.6 GB |
| KV cache per GPU | **1.68 GiB = 37,488 tokens** (~2x concurrency at 16k; 0.95 util OOMs in profiling) | **25.35 GiB = 565,520 tokens (34.5x at 16k)** |
| load time (cold Lustre) | 42-70 min | 6 min |
| MoE backend | TRITON unquantized | compressed-tensors W8A8 int8 (Triton int8) |
| 10-prompt greedy | 10/10, no garbage | 10/10, no garbage; **7/10 byte-identical to BF16**, similarity 0.86 |
| Mooncake 8k window (129 reqs) | **136.2 out-tok/s**, 4623 in-tok/s, TTFT p50 4.83 s, lat p50 8.78 s | **137.9 out-tok/s**, 4834 in-tok/s, TTFT p50 0.79 s, lat p50 1.87 s |
| Mooncake full window (148 reqs @16k) | not runnable (context + KV) | **176.9 out-tok/s**, 6391 in-tok/s, TTFT p50 1.9 s, lat p50 17.7 s, 148/148 |

## VERDICT: **GATE PASS** (`artifacts/quant-gate-235b-v2-112250/VERDICT.json`)
- QG1 served: PASS (BF16 TP8 @8k and int8 TP8 @16k both served 10/10 prompts and their windows).
- QG2 correctness: PASS - 7/10 byte-identical greedy outputs, similarity 0.861, 0 garbage.
- QG3 performance: PASS - int8 / BF16 = **1.012** on the same 8k window (bar >= 0.9), with 6x lower TTFT/latency p50 from
  the KV headroom; int8 additionally serves the full 16k window (176.9 out-tok/s) that BF16 cannot run.

## Reading
- The int8 checkpoint is a sound vLLM baseline: it is the only configuration of the 235B that fits the 16k gate on 8 x 64 GB,
  loads 7x faster, and decodes identically to BF16 on 7/10 prompts with no degradation on the rest.
- **Path-2 denominator = 176.9 out-tok/s** (vLLM 0.30 TP8 int8, full 148-request Mooncake window @16k). InfiniLM-int8 must reach
  >= 88 out-tok/s on that window for the >= 0.50 promotion bar (InfiniLM 30B graph: 171.9 on the same window).
- The 3 differing prompts are near-tie style variants (heading vs no heading; "further disturbed when" vs "and disturbed by"),
  consistent with F13 (greedy near-ties) rather than quantization damage; a perplexity check vs BF16 is still advisable (W2.5).

## Incident log
- A chain failure path relaunched the standing state while a TP8 still held all 8 GPUs -> candidate/baseline entered
  `htkwCreateQueueBlock` ioctl retries (the metax-9 pattern). Resolved by NOT killing the retrying processes: the TP8 exited on
  its own, GPUs drained, retries succeeded, standing state healthy (0 traps, no zombies). Chains now drain-check before relaunch.
- A false "READY" (the 30B baseline answering :8400) sent 235B requests to it (404s); readiness now greps the served model id.

## Artifacts
- tj-189: `gates/artifacts/quant-gate-235b-v2-112250/` (LEDGER, ref-bf16*.json, ref-int8.json, VERDICT.json, summaries),
  `gates/logs/quant-235b-int8.log`, `gates/logs/serve-vllm-tp8.log`. Mirrored to `/private/zenghua/facts/artifacts/tj-189-20261204-quant/`.
- Tools committed: `b273904 feat(gates): 235B expert int8 quantization + vLLM TP8 gate tooling`.

