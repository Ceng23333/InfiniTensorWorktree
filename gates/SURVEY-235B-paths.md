# SURVEY - Adapting Qwen3-235B-A22B-Instruct-2507 on Mars X203 (tj-189): Path 1 (PP=2 / TP=4, BF16) vs Path 2 (W8A8)

takeover-5 "lead", 2026-12-04. Grounded in the frozen 0.835 worktree (`adapt/qwen3-30b-mars-tj189-graph-0.835` = `0db0991`,
tag `v2026.12.03-infinilm-qwen30b-tp4-graph-tj189-0.835`), the lead's 235B notes (`/private/zenghua/qwen3-235b-infinilm-202611{27,28}-*.md`),
the 235B `config.json`, and read-only recon on the pod (`scripts/remote/t9_recon_235b*.sh`). The 30B precondition for P5 is met
(Mooncake ratio 0.835); this survey decides how to spend P5.

## 0. Facts that decide everything

| Fact | Value | Source |
|---|---|---|
| Architecture | Qwen3Moe: 94 layers, hidden 4096, 64 Q heads / **4 KV heads**, head_dim 128, **128 experts, top-8, moe_intermediate 1536**, no shared expert, no dense FFN (`mlp_only_layers=[]`, `decoder_sparse_step=1`), vocab 151936, BF16, 118 shards, **438 GB** | `config.json`, `du` |
| Where the parameters are | ~232B total: **experts ~227B (98 %)**, attention projections ~3.5B, embeddings ~1.2B | computed from config |
| Weights per GPU, 8-way split | BF16: **54.75 GB** (PP2xTP4 = TP8 = 438/8; pipeline split does not change per-GPU weight memory). Experts int8: **~27.4 GB** (+ ~1.2 GB BF16 attention/embeddings) | arithmetic |
| KV per token per GPU | 94 layers x 2 x 1 local KV head x 128 x 2 B = **48 KB** at both TP4 (1 of 4 KV heads) and TP8 (1 replicated local KV head) - matches the lead's "1.58 GiB per card for 128 blocks x 256" | config; lead note |
| Card budget | 64 GB (65536 MiB); observed non-weight memory on the 30B graph server ~21 GB at 12.6 GB KV + 2 GB ATen reserve + graph/arena pools. For 235B BF16 only **~7-8 GB** is left for KV + reserve + pools | `ht-smi`, `/proc/<pid>/environ` |
| Resident KV the 16k gate wants | ~148 reqs x ~5.5k tokens = ~0.8M tokens if all resident; at 16k ctx and 32 concurrency 0.5M | trace stats |
| Engine readiness | `--pp / --pp-stage / --node-rank`, `server/pipeline_worker.py` (one process per non-host stage), `distributed/pipeline_transport.py` (metadata over TCP sockets, hidden states over InfiniCCL p2p), `communication_group.cpp` pp wiring, graph compile is PP-aware (`rank_worker.cpp:297`) | tree |
| Prior 235B runs on this pod (lead, Nov 27-28) | vLLM 0.30 **TP8/no-EP eager: 72.9 tok/s** on a 60-req Mooncake replay (smoke 22.0). InfiniLM **PP2/TP4 static cache: 5.0-5.1 tok/s** (functional gate PASS; per-user decode 5.1 vs 4.5 tok/s - the gap was decode concurrency 1 vs 15, i.e. no paged KV). Paged-KV TP8 adaptation written (`mha_kvcache.cc` allowlist, `runtime.cc` Mars memset fallback - **both in our tree** via the lead's WIP set `49b2394`) but the paged TP8 skip-load **never re-ran** after the memset fix | lead summaries |
| Attention allowlist | `mha_kvcache.cc`: `qwen3_mars_tp8_gqa_decode` = dynamic batch, **8 local Q heads, 1 local KV head** (= 235B TP8 and 30B TP4). 235B **TP4 has 16 local Q heads** -> not covered | tree |
| int8 surface | `torch._int_mm`, `torch._scaled_mm` present. **hcoplib 0.4.15 exposes no int8 ops**; vllm_mars routes int8 MoE to **Triton** (`oracle/int8.py`: TRITON / BATCHED_TRITON; DEEPGEMM disabled on Hpcc). `hpcc_outplace_fused_experts` accepts `use_int8_w8a8` + scales (26-arg schema) but InfiniLM's bridge hardcodes `false`/empty. InfiniLM has `--dtype int8` + I8 dtype map but **no int8 GEMM backend**. No `llmcompressor`; no int8 checkpoint | recon |
| Harness cost on tj-189 | TP4 harness run ~8 min (load-bound, 30B); 235B = 118 shards -> ~15-20 min per load; TP4 graph replay proven (3/3 golden, b8 8/8) | PROGRESS |

## 1. Path 1 - PP = 2 / TP = 4, BF16

### 1.1 Memory budget (per GPU, 64 GB)
| Item | GB |
|---|---|
| weights (47 layers/rank at TP4: 438/8) | 54.75 |
| KV cache: `--num-blocks 352 --block-size 256` -> 90k tokens x 48 KB | 4.3 |
| ATen reserve (`INFINILM_MARS_ATEN_RESERVE_BYTES`, lower from 2 GB) | 1.0 |
| infinicore arena + graph pools + runtime | ~2.5 |
| **total** | **~62.5** (fits, ~1.5 GB headroom) |

Resident KV ~90k tokens -> **16k ctx at ~5-6 concurrent**, or 4k ctx at ~22. The full gate window wants 0.5-0.8M.

### 1.2 Work items
| # | Item | Effort | Risk |
|---|---|---|---|
| W1.1 | Extend the paged-decode allowlist to 16 local Q heads (235B TP4) - or generalize `q->size(2)` to any local head count with 1 local KV head; rebuild (2 min) | 0.25 d | low |
| W1.2 | TP4 paged skip-load b1/b8 on 4 GPUs (weights from 118 shards): shapes, traps, memset fallback, memory headroom measured | 0.25 d | low-medium (paged KV never validated on 235B) |
| W1.3 | PP2xTP4 real weights, two processes (stage 0 `inference_server --pp 2`, stage 1 `pipeline_worker --pp 2 --node-rank 1`), eager: golden vs **vLLM 0.30 TP8 reference** on this pod (the cross-engine check that worked for 30B) | 1 d | medium (load time, memory headroom, PP transport under 8 rank threads x 2) |
| W1.4 | Graph mode per stage (`--enable-graph`, COMPILE_MAX_SEQ=1024, torch AR per TP4 group; the PP send/recv as host ops between segments, like the 97-segment AR-outside path that is golden). Needs: graph pools for 94 layers within ~1 GB; PP-aware capture (`rank_worker.cpp:297`) untested for 235B | 0.5-1 d | **medium-high** |
| W1.5 | Reduced gate: 4k-8k ctx, concurrency <= 8 (like the lead's `--num-blocks 128 --max-cache-len 4096 --max-batch-size 8`), + campaign cells | 0.5 d | low |
| **total** | | **~2.5-3.5 d** | |

### 1.3 Expected outcome
- **Correctness**: achievable; this is the natural bring-up path on the frozen TP4 stack (every TP4 mechanism that produced 0.835 on 30B applies per stage).
- **Performance**: decode graph at 94 layers ~30 ms/step (30B: 15 ms at 48 layers) -> ~33 tok/s per request, ~190 tok/s at the ~6 concurrent requests the BF16 KV budget allows. Prefill stays eager (~2.9k in-tok/s on 30B; 235B has 2x the layers and 8x the expert FLOPs per token -> likely ~1-1.5k in-tok/s). The 16k gate is therefore **both KV-starved and prefill-bound**: expect a ratio well under the 0.50 bar at full context; at 4k ctx / 8 concurrency the gate passes functionally and gives a real 235B datapoint, not a promotion number.
- **Why still do it first**: it de-risks memory, PP plumbing and the TP4 attention shape on real weights before any int8 work, and it reuses the vLLM TP8 reference already measured on this host.

## 2. Path 2 - W8A8 (experts int8, attention/embeddings BF16)

### 2.1 Memory budget (per GPU)
| Item | GB |
|---|---|
| experts int8 (227B x 1 B / 8) + scales | 27.4 |
| attention + embeddings BF16 | ~1.2 |
| KV cache: `--num-blocks 2048` -> 524k tokens x 48 KB | 25.0 |
| reserve 2 GB + pools | ~4.5 |
| **total** | **~58** -> the full 16k gate (0.5M resident tokens) **fits** |

### 2.2 Design choice: experts only
Quantizing only `mlp.experts.*.{gate,up,down}_proj` (98 % of memory) keeps attention/embeddings exact and avoids any int8 path in the 30B-proven attention stack. Activations: per-token dynamic int8 for the expert GEMMs (W8A8) via the Triton `fused_experts` int8 path vllm_mars already selects on Mars; or start with W8A16 (dequant to BF16 per tile) if int8 Triton performance disappoints.

### 2.3 Work items
| # | Item | Effort | Risk |
|---|---|---|---|
| W2.1 | **Port A' (Triton MoE runner) to vllm_mars 0.30** - required for int8 MoE on Mars (hcop has no int8 ops here): `fused_experts_impl` -> `fused_experts`/`ht_fused_experts`, `MoEActivation.SILU`, `moe_align_block_size` location; validate BF16 b1/b8 golden | 0.5 d | low-medium (known API diffs) |
| W2.2 | RTN int8 quantization script (per-output-channel `weight_scale`, compressed-tensors layout) for the 128x3 expert matrices of 94 layers; run on a free GPU: 438 GB read / ~220 GB write on Lustre, ~2-3 h | 1 d | low (RTN); accuracy check needed |
| W2.3 | Loader: int8 expert tensors + scales into torch-backed `w13/w2` (A' already uses `at::empty` + `from_blob`), BF16 elsewhere | 0.5-1 d | low |
| W2.4 | MoE int8 through A'-Triton under graph capture: retain-for-graph discipline for every ATen temporary (the 30B lesson), 3x b1 + b8 determinism | 1 d | medium |
| W2.5 | Accuracy: greedy compare + perplexity vs BF16 on a fixed prompt set (RTN int8 on MoE experts is usually <1 % ppl) | 0.5 d | medium (no reference harness yet; the lead's `scripts/qwen3_30b_hf_reference.py` pattern) |
| W2.6 | Server (16k, MAXB 32) -> probes -> P32 -> full Mooncake gate -> campaign | 0.5 d | low |
| **total** | | **~4-5 d** | |

### 2.4 Expected outcome
- The **only path that fits the full 16k gate** on 8 x 64 GB. Decode in int8: expert GEMM traffic halves; Triton int8 kernel throughput on X203 is **unmeasured** (tuned configs exist for the 30B shape N=768; 235B N=1536 unknown) - decode could be 1.2-1.5x faster than BF16 or no faster. Prefill (the real gap) gains from int8 GEMM throughput if the Triton kernels deliver it.
- Ratio at the full gate: plausible 0.5-0.8 if prefill scales; **not guaranteed** - prefill dispatch is the limiter either way.

## 3. Comparison

| | Path 1: PP2xTP4 BF16 | Path 2: W8A8 experts |
|---|---|---|
| Fits full 16k gate | **no** (~90k KV tokens) | **yes** (~524k) |
| New engine code | attention allowlist (1 line class) + PP bring-up | A' port + int8 loader + int8 MoE under graph |
| New artifacts | none | int8 checkpoint (~220 GB on Lustre) |
| Accuracy risk | none (BF16) | small (RTN per-channel, experts only) - must verify |
| Reuses the 0.835 stack | directly (TP4 graph per stage) | yes, plus the Triton path + retain discipline |
| Effort | ~2.5-3.5 d | ~4-5 d |
| Perf unknowns | graph under PP; prefill | Triton int8 kernels on X203; prefill |
| Deliverable | 235B correctness + reduced-context gate | promotion-grade gate |

## 4. Recommendation

**Do Path 1 first, start Path 2's long poles in parallel, decide at Path 1's reduced gate.**

1. Days 1-3 (GPUs 4-7): W1.1 -> W1.2 -> W1.3 -> W1.4 -> W1.5. Gate = golden vs the vLLM TP8 reference at b1/b8 and a
   4k-8k ctx Mooncake run with zero errors/traps. This is P5.1's precondition probe on real weights.
2. In parallel (CPU + GPU 0-3 windows when the baseline is not needed): W2.1 (A' port - needed regardless) and W2.2 (quant
   script + checkpoint). Both are prerequisites for the only path that fits the promotion gate.
3. Decision after Path 1: if graph-under-PP works and the reduced gate is clean -> proceed to W2.3-W2.6 for the full gate. If PP
   graph capture fails -> fall back to TP8 BF16 (lead's direction; same memory, 8-way AR on the socket transport, 8 rank threads
   capture) or go straight to Path 2 with TP4/TP8 int8.
4. Not recommended: quantizing attention/embeddings (1.2 GB/GPU for 2 % of memory, adds int8 paths to the proven attention stack).

## 5. Open questions to close first (cheap)
- Q1 235B TP4 paged skip-load: does the memset fallback hold at 118 shards and 16 local Q heads? (W1.2, 20 min)
- Q2 Memory headroom with 55 GB weights + 4.3 GB KV: measure the infinicore arena/graph pools on 235B; tune `INFINILM_MARS_ATEN_RESERVE_BYTES`.
- Q3 PP + graph: does `rank_worker.cpp` PP-aware capture produce a replayable segment set with the send/recv as host ops? (W1.4)
- Q4 Triton int8 MoE on X203 for N=1536: a 10-min microbench (`fused_experts_impl` int8 vs BF16 at M=8..64) before committing to W2.4.
- Q5 vLLM 0.30 TP8 on the 235B with the real gate window: the reference number for the ratio (the lead's 72.9 tok/s was a 60-req replay).

