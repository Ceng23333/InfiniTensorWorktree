# ARCH — infinitorch shim vs InfiniLM native (with the captured_tp engine as third column)

Written: 2026-12-11 · Host context: tj-112, Qwen3-8B, Mars X203 (the
"cuda:N" naming is the vendor mapping — the accelerator is "mars").
Companion docs: `notes/QUICKSTART-infinitorch.md` (perf matrix + recipes),
`notes/RESULT-M14-cpbackend-20261211.md`, M11.1 fair-matrix result.

## 1. The two stacks at 10,000 feet

Both stacks execute the same dense-Qwen3 math on the same accelerator, but
they differ in WHO decides the graph of computation:

- **infinitorch shim**: the user's PyTorch/HF *model file* stays the entry
  point ("the file is the entry"). infinitorch impersonates `torch`
  (`import infinitorch as torch`), AST-parses the modeling file into a plan,
  instantiates shim template modules, and dispatches each op either to an
  ic-native kernel (infinicore on the accelerator) or to a sanctioned
  fp32 bridge on a zero-copy torch view. Anything unimplemented is a
  structured `ShimNotImplemented` throw — never a silent torch fallback.
- **InfiniLM native**: InfiniLM's own *engine* is the entry point
  (`infinilm/server/inference_server.py`). The model is loaded by
  InfiniLM's ModelRunner; kernels come from the vllm_mars bridge into
  infinicore/HPCC; scheduling, paged KV, and sampling are engine-owned.
  The infinitorch package is not imported anywhere on this path.

> **Campaign naming trap:** the M11.1 "BP" leg / M13 "shimming leg" /
> `tests/eval_8b_server_infinilm_paged.py` ("shim server") runs
> **InfiniLM's own InferEngine** (paged KV + graph compiling) inside a
> test-owned OpenAI shell — it imports `infinilm` + `infinicore`, never
> `infinitorch`. Its 20-37 ms/tok column is an INFINILM datum, not an
> infinitorch one. The infinitorch surfaces are the vLLM-model.py shim
> (0.6B gm84) and the captured_tp engine (Example 5).

```mermaid
flowchart LR
    subgraph SHIM["infinitorch shim path (the file is the entry)"]
        HF["user HF model file\nmodeling_qwen3.py"] -->|"AST parse"| PLAN["hf/plan.py\nclass/op inventory"]
        PLAN --> TPL["hf/models/qwen3.py\ndense template modules"]
        TPL -->|"torch API calls"| IT["infinitorch\nTensor = zero-copy view\non foreign handle"]
        IT -->|"ic-native ops"| IC1["infinicore kernels\nmatmul_ rms_norm_ silu_and_mul_\nembedding_ copy_ ..."]
        IT -->|"sanctioned bridge"| BR["torch fp32 bridge\nsoftmax rope mask argmax\n(reported, deliberate)"]
        TPL -.->|"unimplemented site"| NI["ni.ShimNotImplemented\nstructured throw + ledger"]
        subgraph MEMS["memory: shim-owned"]
            ARENA["memory/arena.py\narena append (copy_)"]
            SC["memory/static_cache.py"]
        end
        GR["services/graph/coordinator.py\nTorchSegment capture/replay"]
        TPL --> GR
        ARENA --- TPL
        SC --- TPL
    end

    subgraph NATIVE["InfiniLM native path (the engine is the entry)"]
        SRV["infinilm/server/inference_server.py\nOpenAI-compatible API"] --> ENG["AsyncLLMEngine\ninfinilm/llm/llm.py"]
        ENG --> MR["ModelRunner\ninfinilm/llm/model_runner"]
        MR -->|"kernel bridge"| VM["vllm_mars plugin\n(platform = mars)"]
        VM --> IC2["infinicore / HPCC kernels\n(libinfinirt runtime)"]
        MR --> PG["paged KV cache\nbackend=native (F-M9-8a)"]
        ENG --> SCHED["engine-owned scheduler\nbatch, sampling, EOS"]
    end

    IC1 --- DEV[("Mars X203 cards")]
    IC2 --- DEV
    BR --- DEV
```

## 2. Control points — what each stack owns

| concern | infinitorch shim | InfiniLM native |
|---|---|---|
| entry point | the user's modeling file (AST plan binds it; drift fails loudly) | `inference_server.py` (InfiniLM CLI) |
| op dispatch | per-op: ic-native vs sanctioned bridge, enumerated in `ni.IC_NATIVE_OPS` / `BRIDGE_SANCTIONED_OPS` | engine kernels via the vllm_mars bridge (compiled/fused) |
| unsupported surface | structured `ShimNotImplemented` + JSONL ledger (collect mode enumerates the complete missing surface) | engine either implements it or the model is out of scope |
| KV memory | shim-owned: arena append (`copy_` primitive) / static cache | engine-owned: paged blocks (256-token blocks, native backend) |
| graphs | opt-in per-decoder capture (`services/graph` TorchSegment; M14: the captured_tp engine captures per-(layer, s)) | engine graph windows (`--enable-graph`, `INFINI_FA_INGRAPH=decode`, graph-private ATen pools) |
| TP | none in the shim template (TP4 lives in the captured path only) | native `DistConfig tp_size` (libinfiniccl all-reduce) |
| generation loop | caller's loop over the shim model (`model.generate()` untouched) | engine loop (scheduler, sampling, EOS, streaming) |
| deployment shape | in-process library — wherever the user's script runs | a server process (cards 0-3 in the campaign) |
| decline discipline | declines AT API entry (`require_device`, `require_engine`) before resources are taken | n/a (out of scope models fail in the engine) |

## 3. One decode step, side by side

```mermaid
sequenceDiagram
    autonumber
    participant U as caller / client
    participant S as infinitorch shim template
    participant K as ic kernels (infinicore)
    participant E as InfiniLM AsyncLLMEngine
    participant M as ModelRunner + vllm_mars

    rect rgb(235, 244, 255)
    Note over U,K: shim path (in-process: Example 2 model-file shim, Example 6a binding, Example 5 engine)
    U->>S: hidden h at step t
    S->>K: rms_norm_(layernorm)
    S->>K: matmul_(qkv GEMM) / silu_and_mul_(MLP)
    S->>S: bridge fp32: rope, softmax, mask, argmax
    S-->>U: next token (caller owns the loop)
    end

    rect rgb(240, 255, 240)
    Note over U,M: native path (Example 4: engine owns everything)
    U->>E: POST /v1/chat/completions (stream)
    E->>E: scheduler picks request, builds batch
    E->>M: run step (paged KV read, fused kernels, graph replay)
    M->>M: TP all-reduce (libinfiniccl) inside capture window
    M-->>E: logits -> sample -> token
    E-->>U: SSE chunk (engine owns EOS/usage)
    end
```

The structural difference that the perf matrix reflects: on the shim path
every step re-enters Python between ops (bridge hops are visible; graphs
collapse this only where a decoder was captured), while on the native path
the engine's step is one scheduler-owned call with compiled kernels and —
since `--enable-graph` — captured decode windows. That is why vLLM/native
is flat across the I/O ladder while the shim pays a per-step Python/bridge
term, and why the captured_tp engine's cost grows more slowly with context
than InfiniLM's paged path (+25% vs +62% native, +87% shim-eager).

## 4. Memory & graphs architecture

```mermaid
flowchart TB
    subgraph SHIMM["shim memory"]
        H["tensor.py\nTensor = zero-copy view of a\nforeign (infinicore) handle"] --> A["arena.py\nKV rows appended with ic copy_"]
        H --> ST["static_cache.py\ncaptured decoders' fixed buffers"]
        A --> G1["graph coordinator\nTorchSegment: warmup -> capture\n(shared pool) -> replay"]
    end
    subgraph NATM["native memory"]
        P["paged KV\nblock_size=256, num_blocks=512"] --> G2["graph capture windows\nINFINI_FA_INGRAPH=decode\ngraph-private ATen pools"]
        P --> B["block allocator\n(engine scheduler)"]
    end
```

- The shim never allocates torch tensors for model state: a shim `Tensor`
  is a view over an infinicore handle, so every "allocation" is an ic-side
  arena append. Graphs (where captured) replay against fixed addresses —
  this is why the shim's captured decoders need static caches.
- The native engine owns a paged block pool and captures decode-window
  graphs against its own allocator (graph-private pools guard ATen
  allocations during capture windows). Prefill/paging/scheduling are all
  engine services the shim simply does not have — the shim's user code
  plays that role.

## 5. The captured_tp engine — the shim's own TP4 backend (M14)

A third deployment shape: an EXPLICIT engine object in-process
(`infinitorch/backends/captured_tp.py`), whose math is the campaign's
frozen `CapturedTP4` module — per-rank CUDA graphs (one rank thread per
card, cards 4-7), ctypes libinfiniccl collectives between replays,
span-by-span attention-graph capture with lockstep barriers, capture-once
warm-up. It is NOT a `generate(backend=...)` kwarg: attach/warm/generate/
stats/release is a resource lifecycle, declined at attach (MoE, <4 cards,
non-dense, arena overflow, second instance). It exists so the campaign's
captured path is reachable from the shim's world as a construction-scoped
backend — see Example 5.

## 6. Which stack, when (from the campaign cross)

| you want | use |
|---|---|
| best served perf today (Qwen3-8B TP4) | vLLM graph-on (6-7 ms/tok across the ladder) |
| to run YOUR model file, user-loop semantics, with ic kernels | infinitorch shim — the 0.6B vLLM-model.py instrument (Example 2, gm84) or the HF binding (Example 6a); the captured_tp engine is the 8B TP4 in-process surface (Example 5, 24.5-33.4 ms/tok). NOTE: Example 1 (20-37 ms/tok) is the InfiniLM paged ENGINE in a tests shell — no infinitorch code on that path, despite the campaign's "shim server" nickname |
| a production OpenAI endpoint on InfiniLM | native entry (Example 4) — 28.9-46.9 ms/tok measured, engine-owned scheduling/streaming |
| the campaign's captured path as an in-process engine | captured_tp (Example 5) — 24.5-33.4 ms/tok, capture-once warm-up, parity-gated |
| to know what is NOT implemented | shim NI ledger (Example 3) — the throws enumerate the missing surface cheaply |

Accounting caveat (same as the quickstart matrix): shim/BP, vLLM and
native-probe numbers are host-wall/client-side families; the captured_tp
engine is server-internal. Within-column deltas are exact; cross-column
comparisons are directional.
