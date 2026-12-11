# Architecture — shim-v3 CP leg, iter-4b state (L-wholelayer-torchonly)

Tree: promoted candidate md5 `c51915c9615e36cb4c2879ce3da1ed74` (tag `v2026.12.10-shim-v3-m9-cpresume`).
Source of truth: `vendored_vllm/m9_captured_paged.py` (442 lines, `CapturedPagedDecoder`).
Redrafted 2026-12-10 — supersedes the iter≤3 (mixed ic+torch segments) diagram.

## 0. Where the CP leg sits (eval topology)

```
 evalscope ──HTTP /v1──▶  tests/eval_8b_server_paged.py  :8807  ──▶ CapturedPagedDecoder.step()   [CP leg, this doc]
 evalscope ──HTTP /v1──▶  tests/eval_8b_server_infinilm_paged.py :8812 ──▶ InfiniLM native paged engine [BP leg]
 evalscope ──HTTP /v1──▶  tests/eval_8b_server_vllm.py           :8813 ──▶ vendored mars vLLM offline      [VL leg]
                          (P>1: eval_8b_server_paged_batched.py :8814 = CPB interleave)
```

## 1. Build-time (one `CapturedPagedDecoder.__init__`, outside any graph)

```
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │ WEIGHTS (torch-only copies)         │ FIXED BUFFERS (ic-owned ⇄ torch views)  │
 │  per layer: wq,wk,wv,wo,wg,wu,wd    │  h/h_t (residual carrier)               │
 │  = weight.t().contiguous()          │  ln1_t, ln2_t, q2/k2/v2_t, q_rope/k_rope│
 │  pre-transposed OUTSIDE graphs      │  attn_out_t, o_out/gate/up/act/mlp_out  │
 │  (plain torch.matmul targets; no    │  lnf_t, logits_t, tok_t, cos/sin tables │
 │   ic handles retained for these)    │  _sin_neg_buf, KV roll (L-roll scratch) │
 ├─────────────────────────────────────┴─────────────────────────────────────────┤
 │ FOREIGN-MEMORY BRIDGE: every torch tensor handed to ic is wrapped             │
 │   h_ic = from_torch(t); _ctx.retain_external(h_ic._prov.data, nbytes)         │
 │   → fixed-address retained ic handles, retained ONCE before any recording     │
 │   (ic graphs reject unretained foreign operands)                              │
 ├───────────────────────────────────────────────────────────────────────────────┤
 │ GRAPH COORDINATOR (GraphCoordinator, one shared cuda graph_pool)              │
 │   coord.torch_seg("pre_{li}",  seg_pre,  pool)   ×36                          │
 │   coord.torch_seg("post_{li}", seg_post, pool)   ×36                          │
 │   coord.torch_seg("lnf"), coord.torch_seg("lmh")                              │
 │   → 74 torch-only CUDA graphs   (2×36 + lnf + lmh)                            │
 │   F-M9-30: stage fns bound via DEFAULT ARGS (late-binding → layer-35-for-0)   │
 │   M9CAP_PARTIAL=1 fallback: only post-chain captured, pre-chain eager         │
 └───────────────────────────────────────────────────────────────────────────────┘
```

## 2. Decode step (`step(req, token_id)` — T=1, exact shapes only)

```
 step(req, token_id)
 ├─ eager  tok_t.fill_(token); h_t ← F.embedding(tok, wemb)        torch, fixed buffer
 ├─ eager  cos/sin ← tables[seqlen_t]; sin_neg = sin·negsign       staging the graphs baked
 ├─ ic     svc.begin_request(req, 1)                               paged KV bookkeeping
 │
 │  for li in 0..35:  ─────────────────────────────────────────────────────────
 │   ▶ REPLAY pre_{li}          ONE hcGraphLaunch
 │        seg_ln1  : RMSNorm(h_t) fp32 chain → ln1_t
 │        seg_proj : q2/k2/v2 = ln1_t @ wq/wk/wv        torch.matmul, wT copies
 │        seg_pre  : per-head q/k RMSNorm + fused RoPE  (cos + rot(sin_neg))
 │   ▶ EAGER _eager_attn(li)    NOT captured (L4b rule)
 │        KV append → roll; paged attention: softmax fp32 → attn_out_t
 │        (in-graph dynamic index writes corrupt; padded captured attn is
 │         N-sensitive non-bitwise — F-M9-5)
 │   ▶ REPLAY post_{li}         ONE hcGraphLaunch
 │        seg_o    : o_out = attn_out @ wo; h_t += o_out        residual
 │        seg_ln2  : RMSNorm → ln2_t
 │        seg_mlpa : gate = ln2 @ wg;  up = ln2 @ wu
 │        seg_act  : act = silu(gate) · up                      (F.silu)
 │        seg_mlpb : h_t += act @ wd                            residual
 │  ────────────────────────────────────────────────────────────────────────────
 │  ▶ REPLAY lnf : final RMSNorm      ▶ REPLAY lmh : logits = lnf @ lm_head.T
 │
 ├─ ic     svc.commit(req, 1)
 └─ sync   _ctx.sync_stream()  ×1   (ic-side barrier, F-M8-P1-8)
           torch.cuda.synchronize() ×1
 → logits_t [1, vocab]
```

## 3. One decode step, as a sequence

```mermaid
sequenceDiagram
    participant H as Host python
    participant TG as 74 torch CUDA graphs
    participant IC as InfiniCore ic (eager)
    Note over H: eager embed + cos/sin/sin_neg staging into fixed buffers
    H->>IC: svc.begin_request(req)
    loop li = 0..35
        H->>TG: replay pre_li (ln1 → qkv matmul → qk-norm+RoPE)
        H->>IC: KV append (roll) + paged attention
        H->>TG: replay post_li (o → ln2 → gate/up → silu·up → down + residuals)
    end
    H->>TG: replay lnf + lmh (logits)
    H->>IC: svc.commit(req)
    H->>IC: sync_stream ×1
    H->>H: torch.cuda.synchronize ×1
```

## 4. Before → after (what iter-4b changed)

```
 iter ≤3 (mixed ic+torch)                    iter 4b (torch-only whole-layer)
 ┌ ic graph segs: proj|o|mlpa|mlpb ┐         ┌ 2 torch graphs/layer + eager attn ┐
 │ C.matmul_ ic ops in closures    │         │ torch.matmul on SAME (in,out) wT  │
 │ torch segs interleaved          │   ⇒     │ zero intra-layer torch↔ic         │
 │ ~290 hcGraphLaunch /step        │         │ ~42.6 hcGraphLaunch /step         │
 │ ~150–200 hcStreamSync /step     │         │ ~5.3 hcStreamSync /step           │
 │ 37.1675 ms/tok (pinned base)    │         │ 22.1461 gate / 21.4807 repro      │
 └─────────────────────────────────┘         └ Gate A ≤28.2404 SURPASSED ─────────┘
```

## 5. What is and is not bypassed

| Still on the InfiniLM/InfiniCore side | Moved to vendor torch (ATen→MACA) |
|---|---|
| model hosting via `infinitorch` buffers + vendored model layers | dense math of ln1/proj/pre_attn (q/kv GEMMs, RoPE) |
| KV cache + paged attention (eager, between graphs) | o/ln2/mlpa/act/mlpb GEMM+MLP math |
| stream mgmt: `foreign_stream_attach()`, `sync_stream()` | lnf/lmh (norm + logits GEMM) |
| foreign-handle lifecycle (`from_torch` + `retain_external`) | residual adds, softmax-free parts |

Runtime is not bypassed — only the dense-math dispatch path changed; ic keeps memory,
KV/paged attention, streams, and the foreign-handle contract. Bitwise anchors: torch-vs-ic
GEMM parity on all 7 decoder shapes; layer-0 eager-vs-replay maxabsdiff 0.0 (t=1, t=5);
gm82 8B stream parity PASS.

## 6. Hard constraints carried by this architecture

- **Exact shapes only** — captured graphs are T=1/shape-frozen; prefill and other N run eager.
- **KV-append + attention stay eager** (L4b) — the price of bitwise replay.
- **Default-arg binding** for merged closures (F-M9-30).
- **Mixed torch+ic closures corrupt on replay** (probe2a) — never re-mix.
- One ic barrier + one torch sync per step, never per segment (F-M8-P1-8).
