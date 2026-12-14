# `InfiniTorchModelProvider` interface sketch — M15 P0 (BLOCKING)

Written: 2026-12-12 (S0 of `PLAN-M15-il-provider-ruleset-20261212.md`) ·
Class name of record: `InfiniTorchModelProvider` (M13 standard form —
self-describing: models defined in the infinitorch torch-semantic surface,
hosted by the engine; names the torch-semantic side of the wiring model
below). The draft-era name `ExternalModelProvider` survives only in
pre-rename revisions.
Status: **SPEC CONFIRMED (operator, 2026-12-12) · E2 MATERIAL DELIVERED** —
the `mha_kvcache` op is exposed to python and proven (A/B in
`artifacts/m15/m15_e2_kernel/`: v-0 bitwise vs fallback, v-1 near-tie fork
at step 6 = the F-M8-P1-5 class, recorded) · Vendor co-sign: Reviewer:
____________ · Sign-off date: ____________

Sign-off gates W3 (C++ hook) ONLY. W1/W2 (ruleset + prototype) are fully
shim-side and proceed in parallel — that is R1's mitigation.

## Purpose + the one-crossing insight

Host the shimming model instances INSIDE the InfiniLM production engine.
InfiniLM's model state is already infinicore tensors — the same handle space
as the shim's zero-copy views — so the boundary collapses to ONE C++↔Python
crossing per decode step: the engine keeps scheduler, paged KV and API
server; the provider owns forward (init / weights / step / capture policy).
Two instances ride the same hook:

1. **HF-bound instance** — the HF modeling file bound by the shim
   (`from_modeling_file`; provider-ready by construction).
2. **vLLM-shim instance** — `vllm_qwen3_model_v3.py` semantics via the
   `vllm_compat_il` vendored ruleset (zero model-file edits).

## The wiring model — how torch semantics reach the stack

infinitorch is a torch-shaped facade over the stack (infinicore + InfiniLM).
THREE proven bridges carry torch semantics down; the provider hook
formalizes exactly these at the engine boundary — the provider IS the
torch-semantic side of the bridge, not a new mechanism:

```
        torch semantics side (the provider's world)
  vendor torch: HF kernels, torch streams, torch-tensor parameters,
  the vendored/plan-template model definitions, torch GEMM/score math
     |
     | (1) MEMORY bridge — ONE handle space, zero-copy both ways
     |     from_torch / to_torch / to_torch_view(data_ptr, shape,
     |     strides, ic_dtype, device): ic storage surfaces as torch
     |     tensors and back WITHOUT copies (probe-A mechanism,
     |     bitwise-verified, tests/m8_probe_layer.py). Shim nn keeps
     |     plain torch tensors as parameters (storage owned by torch);
     |     engine state is ic handles. This bridge is why the boundary
     |     collapses to ONE crossing per step.
     |
     | (2) MATH bridge — sanctioned dispatch, recorded per site
     |     the import flip (import infinitorch as torch) dispatches
     |     module-level ops; heavy ops go to ic kernels where proven
     |     (ic GEMM M9_IC_GEMM/P2; the mha_kvcache_ decode branch);
     |     HF-exact math stays on vendor torch BY DECISION (fp32
     |     softmax/rope/mask/argmax — F-M8-P1-4: ic GEMM with foreign
     |     buffers was nondeterministic on that build; determinism wins).
     |
     | (3) EXECUTION bridge — streams + allocation discipline
     |     every tier crossing syncs BOTH sides (ic context.sync_stream
     |     + torch.cuda.synchronize — F-M8-P1-8: torch's sync does NOT
     |     cover ic/hcblas streams); foreign_stream_attach() lets
     |     captured ic segments and torch segments share one sequencing
     |     domain (GraphCoordinator dual capture, M3/M4/L4b/L4c line);
     |     allocation order is POOL FIRST (F-M8-P1-6: ic ranges claimed
     |     before torch caching segments form, or the arena grows through
     |     torch-owned memory and corrupts deterministically).
     v
        stack side (the engine's world)
  infinicore handles + paged KV pool + scheduler + C++ kernels +
  DistConfig collectives + the API server
```

**What the provider guarantees = the three bridges, formalized at the
engine boundary:**

- Bridge (1) IS the handle-adoption question (checklist Q1): either the
  engine adopts provider tensors as model state or the provider adopts
  pool storage as torch views — either way ZERO copies; which direction is
  native decides the from-blob API ask.
- Bridge (2) IS exposure E2: stack kernels exposed as python-callables
  with TORCH-SHAPED arguments (q4, pool views, table, t0, scaling), so the
  torch-semantic call site (`self.attn(q, k, v)`) is unchanged.
- Bridge (3) IS the GIL/stream contract (Q4) plus init-time ordering: the
  engine claims pool/handle ranges BEFORE provider weight adoption starts
  (pool first, weights second — the F-M8-P1-6 order at the engine
  boundary), and the per-step crossing syncs both sides exactly once.
- Per-step provider invariants: B=1 serialized; pool slots written BEFORE
  the gather each step; no allocation mid-serve; capture policy fixes
  graph ownership at init only.

## The two exposures the ruleset depends on (the sketch MUST state these)

- **E1 — per-step paged metadata.** The engine already computes, for its own
  `forward_raw`, exactly the data the shim core needs. The exposure is to
  hand the provider that same per-step bundle (see the surface table below).
  Precedent: the tests server (`tests/eval_8b_server_infinilm_paged.py`)
  drives `forward_raw` with precisely these kwargs today.
- **E2 — python-callable paged-attention kernels.** The ruleset's decode
  branch calls the IL paged-attention kernel (`mha_kvcache_` branch)
  directly from Python. Precedent: gm84 drove the IL paged service from
  Python at 0.6B; the tests server exercises the decode branch per step.

## Hook interface (C++ calls INTO Python)

```python
class InfiniTorchModelProvider:                     # shim-side face; engine holds a ref
    def init(self, engine_face, hf_config, dist_config, cache_config) -> None
        # one-time; engine_face carries the E1/E2 exposures (below);
        # MUST NOT run model math here.
    def load_weights(self) -> None                # B4: the ruleset's own loader
    def step(self, step_ctx) -> int               # -> greedy argmax token id (B5);
                                                  # ONE C++->Python crossing per step
    def capture_policy(self) -> str               # "OFF" | "PROVIDER_SIDE" (G-E stretch)
```

- **Registration contract**: the engine accepts `provider=` at construction
  (alongside `model_path`); when a provider is present the engine SKIPS its
  native model load (`load_model_state_dict_by_file`) and routes every step
  through `provider.step`. No silent fallback to the native model path, ever.
- **Error contract**: an exception escaping `init/load_weights/step` is a
  structured engine failure (request fails loud, engine stays alive); it is
  NEVER swallowed into a native-model retry.

## E1 surface — the step context (B2 source, verbatim `forward_raw` bundle)

| field | shape/dtype (as `forward_raw` takes today) | shim meaning |
|---|---|---|
| `input_ids` | `[B, T]` int64 | tokens of THIS step (prefill T>1, decode T=1) |
| `position_ids` | `[B, T]` int64 | absolute positions |
| `past_kv_lengths` | `[B]` int32 | → `t0` |
| `total_kv_lengths` | `[B]` int32 | sanity vs `t0 + T` |
| `input_offsets` | `[B+1]` int32 | row bounds (B=1 committed) |
| `cu_seqlens` | `[B+1]` int32 | varlen bookkeeping (B=1 committed) |
| `block_tables` | `[B, max_blocks]` int32 | → `table` (row 0, trimmed to used) |
| `slot_mapping` | `[T]` int64 | → `slots` as `(pos // block_size, pos % block_size)` |

The translation itself lives in the RULESET (`vllm_compat_il.StepContextFeed`),
not in C++ — the engine only exposes the bundle verbatim. Target shape is
the shim's `{"slots", "table", "t0"}` dict; `block_size` comes from
`cache_config`. Open question for the vendor: pass the bundle as the
`forward_raw` kwargs verbatim, or as a typed struct? (Verbatim preferred —
zero translation drift against the tests server's proven call.)

## E2 — kernel exposure (B1)

- **Decode branch (`mha_kvcache_`)**: python-callable, per-step, needed at
  8B TP1 shapes: `q [T, H, D]` bf16 + pool access + block table + scaling →
  `[T, H*D]`. gm84 precedent says yes at 0.6B; **8B TP1 is the proof** (R3).
- **Prefill branch**: F-M9-8a recorded the paged `mha_varlen` prefill kernel
  broken on the M9 build (the decode-only workaround exists for that
  reason). M15 ruleset default: `T>1` steps run the shim's OWN gathered-view
  score math (proven path, structural parity with the shim ground truth);
  `T==1` runs the IL kernel. **Vendor question: is varlen prefill fixed and
  python-callable on the CURRENT build?** If yes and it passes parity, the
  ruleset adopts it behind the same face; until then the fallback stands.
- **Stream/sync contract**: the F-M8-P1-8 lesson binds the ruleset side
  (ic stream sync + torch sync before results are read); E2 must state which
  stream the kernel enqueues on and whether the caller must sync.

## Handle adoption (W0 decides)

Shim params are ALREADY infinicore handles (the shim-v3 facade is
handle-first). The engine must treat provider-supplied handles as model
state without copying. Question: does infinicore expose from-blob adoption
(engine adopts a raw buffer into a pool-typed ic tensor), or can the pool
hold foreign ic handles directly? Fallback if neither: zero-copy torch views
at the boundary each step (probe-A mechanism) — correctness-safe, cost
documented, decided BEFORE W3 starts.

## Collectives over DistConfig (B7 — TP1 now, M15b reserved)

M15 is TP1: identity collectives (`infinitorch.dist` `noop`). The sketch
RESERVES the M15b exposure shape: the `DistConfig` process group's
collectives (`all_reduce` / `all_gather` / `broadcast`) as python-callables
that honor engine stream semantics, with the M14 `_SHARD_PLAN` (253/253
bitwise-proven) as the shard contract. Nothing TP4 ships in M15.

## GIL/threading contract (B=1 benign)

- `step` is serialized: scheduler B=1 (committed regime), host harness holds
  one lock (ic device context is thread-local — the tests server pattern).
- GIL held for the duration of the Python `step` call; the provider spawns
  no threads and never re-enters the engine.
- Vendor confirms: is the hook called on the engine's scheduler thread?

## capture_policy (G-E stretch)

- `vllm_compat_il` declares `OFF` (B6 accepted restriction: host-eager,
  graphs-off, B=1 — known, accepted cost).
- `PROVIDER_SIDE` is reserved for the HF-bound instance's stretch column
  (G-E); the engine asks ONCE at init and does not re-negotiate mid-serve.

## Open questions for vendor sign-off (the checklist)

1. Handle adoption: from-blob vs foreign-handle vs view-at-boundary (above).
2. Kernel callability at 8B shapes: exact `mha_kvcache_` python signature;
   varlen prefill status on the current build (F-M9-8a follow-up).
3. E1 form: verbatim `forward_raw` kwargs vs typed struct.
4. GIL: hook thread + reentrancy guarantees as stated?
5. Registration: `provider=` constructor arg vs post-construction
   `register_provider()` (constructor preferred — construction-time concern,
   the M14 `backend=`-kwarg lesson applied at the engine boundary).
6. capture_policy negotiation point (init-once) confirmed.
7. Error contract (structured failure, no native fallback) confirmed.
8. Which engine build/branch carries the hook (the G-R R2′ rerun and the
   hosted legs must share it; the pre-hook tree would defeat G-R).

## Recommended answers (CONFIRMED by operator 2026-12-12 — vendor co-sign pending)

Each recommendation names the mechanism it rides on; all are exercised
end-to-end by S1/S2 (bitwise 0.6B first-break, sane 8B prototype) unless
noted.

1. **Handle adoption → view-at-boundary for M15; from-blob as the M15b
   upgrade path.** Engine OWNS the paged pool and exposes per-layer torch
   views (probe-A, `[NB,BS,KVH,D]`, bitwise-proven in
   `tests/m8_probe_layer.py`); provider params stay torch tensors on the
   bridge tier (storage owned by torch — the M8/F-M8-P1-4 decision).
   With bridge-tier math, params never need ic adoption in M15; the pool
   view covers KV. from-blob adoption is a new infinicore API — explicitly
   OUT of the M15 critical path; revisit only if profiling shows view
   overhead (M15b decision, not a blocker).
2. **E2 signature → decode branch as a python-callable with torch-shaped
   args: `decode_attn(q4 [T,H,D] bf16, pool_k, pool_v views, table
   list[int], t0 int, scaling float) -> out [T,H*D]`; declare the enqueue
   stream; prefill stays on the ruleset's score math for M15 regardless.**
   The fallback path is already bitwise at 0.6B and sane at 8B — E2 is a
   PERF upgrade, not an M15 correctness gate. Vendor ask: provide/confirm
   the callable + stream; varlen-prefill callability status is
   informational (M15b), per the F-M9-8a note.
3. **E1 form → verbatim `forward_raw` kwargs** (input_ids, position_ids,
   past_kv_lengths, total_kv_lengths, input_offsets, cu_seqlens,
   block_tables, slot_mapping — same names/shapes/dtypes as the engine
   passes today). Zero translation drift against the tests server's proven
   call; the ruleset's StepContextFeed consumes exactly this (S2 adapter
   proof validated against it). Metadata is small ints — no perf reason
   to reshape.
4. **GIL/threading → hook on the scheduler thread; GIL held for the step
   duration; no reentrancy; provider spawns no threads.** Benign at the
   committed B=1 regime (the tests server/gm84 pattern already runs one
   lock; ic device context is thread-local). Vendor confirms the scheduler
   is single-threaded at B=1 and no worker touches provider state
   concurrently.
5. **Registration → constructor arg `provider=`** (model_path optional
   when provider present; engine SKIPS the native model load). The M14
   `backend=`-kwarg lesson at the engine boundary: the provider changes
   deployment shape (weights source, pool ownership, capture policy) — a
   construction concern, fixed at construction; post-construction
   registration invites mid-serve swaps.
6. **capture_policy → confirmed init-once, immutable for the engine
   instance.** `OFF` for the vLLM-shim instance (B6 accepted);
   `PROVIDER_SIDE` reserved for the HF-bound stretch (G-E). Capture
   ownership is a construction resource (F-M9-13: capture state is
   process-wide); mid-serve renegotiation would invalidate graph state.
7. **Error contract → confirmed.** Exceptions escaping
   init/load_weights/step are structured engine failures: the request
   fails loud, the engine stays alive, the error carries provider context;
   NEVER swallowed into a native-model retry (a silent fallback would
   silently change numerics — different math path — the one thing M15
   must not do). Provenance tags provider + engine build on every served
   row (the G-A criterion already requires it).
8. **Build/branch → a vendor branch off the CURRENT hybrid-graphfix ISO
   tree** (the build the M14 anchors were measured on), pinned; G-A/G-B
   and the G-R native rerun run on exactly that build, stamp recorded in
   provenance. A different base would confound G-R (the anchors live on
   hybrid-graphfix). Vendor names the branch + build stamp.

**Net vendor asks (the minimal set):** confirm 3–7 as written (contract
formalization only); for 1, accept view-at-boundary for M15; for 2,
provide the `mha_kvcache_` python callable + stream declaration; for 8,
name the branch + build stamp. Items 2 and 8 are the only ones needing
vendor MATERIAL (not just confirmation).

## Acceptance

Sign-off line above (reviewer + date) is the S0 exit criterion. Any answer
that changes the hook signature or the two exposures sends this sketch back
to draft; W1/W2 artifacts tolerate signature-independent rework only.
