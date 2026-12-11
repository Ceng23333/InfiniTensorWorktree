# PLAN — fixing native flash-attention adaptation on Mars (F-M9-8a), standalone of shim work (2026-12-09, tj-112)

> Scope: the NATIVE InfiniLM/InfiniOps flash-attention paged-prefill path only.
> Excludes all shim-v3 model work. Success = native paged engine (BP leg) produces
> correct output on Qwen3-8B and fills the campaign's BLOCKED cell.
> Blocked fact base: F-M9-8a — `mha_varlen` InfiniOps provider **index 16**
> (FlashAttn@16, inside closed `libinfiniops`) returns garbage whenever
> `block_table` is supplied in varlen/prefill mode; decode provider
> (`mha_kvcache_`) is bit-exact; wrapper guard `is_supported` passes (all
> preconditions hold); degenerate single-block case (identity table `[[0]]`)
> still fails; block 256/512 identical; kv dtypes identical.

## Fact base (verified, with evidence paths)

| Fact | Evidence |
|---|---|
| Decode branch bitwise-correct (KV writes, tables, metadata all good) | `logs/m9/bp_debug4.log` (1-tok A/B, all `same=True`) |
| Prefill branch soup from token 0, incl. identity block_table | `logs/m9/bp_debug4.log` |
| `paged-attn` backend is a removed throw-stub | `paged_attn.cpp` (both fns throw "temporarily removed") |
| Mars provider index hard-coded to 16, dispatch blind-trusts it | `mha_varlen_infiniops.cc:22-35` + `infiniops_impl.hpp:118-140` ("Trust the caller-selected index") |
| Wrapper guard passes for Qwen3-8B shapes | `is_supported(...)` audit vs 32q/8kv/hd128/bf16/256-block |
| Identical dispatch in every adapting worktree | byte-same file in mear-235b and dsv4-round27 trees |
| mear-235b instrumented this exact call (layer-0 paged q/k/v/slot/cache-block dumps) | their `flash_attn.cpp` diff + `debug_utils/graph_checkpoint.hpp` |
| Adjacent vendor garbage precedent, worked around host-side | mear `artifacts-metax-batched-greedy.patch` (n_out>1 garbage ids on MetaX) |
| Qwen3-0.6B paged reportedly passed (mear README) → shape/scale-specific suspicion | mear `InfiniLM/README.md:128` |
| static-attn backend exists and is the correct contiguous path | `backends/static_attn.cpp` (7777 B, real impl) |

## Phase P-A — black-box provider characterization (C++ harness, no model)

Goal: classify the failure mode so the vendor (or a wrapper workaround) can act
in one round-trip. Build `mha_varlen` A/B harness (extend Ask 4's minimal repro):
paged call (with block_table) vs contiguous call (3-D K/V, no table) on
**identical logical data**, Mars device, then diff outputs by signature:

| Probe | What it decides |
|---|---|
| output = attention over WRONG rows (shifted/offset pages)? vs zeros vs garbage | addressing bug vs kernel-crash-class |
| identity table `[[0]]`, 1 block | fails (known) — baseline |
| GQA ratio sweep: 2/1, 4/1, 8/1 (32q/16kv, 32q/8kv), kv_heads 1 | is it GQA-specific? (0.6B passed: 16q/8kv=2:1 — sweep the ratio boundary) |
| head_dim 64/96/128 | dim-specific kernel path? |
| batch: 1 vs 2 sequences; cu_seqlens patterns | batch-dependent vs single-seq |
| bf16 vs fp16 | dtype-path |
| block sizes 256/512/1024 | page-size dependency beyond %256 |
| stride variants (contiguous vs strided q/out) | guard bypass class |
| **provider index sweep**: force indices 0/8/17… via `configForImplementation` | do OTHER implementations exist and pass on Mars? `activeImplementationIndices` may list more than 16 despite the "empty list" note — listing probe first |

Deliverable: `artifacts/fa_probe_matrix.json` + a failure-mode paragraph.
Effort: ~half session. This is the highest-value step: it either finds a working
alternate index (instant fix) or produces the vendor-grade repro matrix.

## Phase P-B — InfiniOps build audit (cheap, parallel with P-A)

The provider is versioned inside `libinfiniops`, and lineage envs pin it
(`PIN_IC_INFINIOPS=…` in `v2026.11.03-qy-lmhead-tp-nccl.env`). Audit:
1. `libinfiniops` builds present across worktrees (`build/prefix/lib`, mear,
   dsv4 trees) — md5 + any version strings (`strings libinfiniops.so | grep -i version`).
2. If >1 build exists: swap-in test (LD_PRELOAD/LD_LIBRARY_PATH) of each against
   the P-A harness — the bug may already be fixed in a newer provider.
3. If only one build: ask vendor (Ask 4) for the FlashAttn@16 changelog + a
   fixed drop-in .so.

## Phase P-C — InfiniLM-side prefill reroute (the real fix candidate; no provider change)

Idea: **never call the broken provider.** Both neighboring paths are proven
correct: `mha_kvcache_` (decode) and `static-attn` (contiguous). Compose prefill
from correct ops:

Option C1 (C++, cleanest): in `flash_attn.cpp` prefill branch —
  - if the whole prompt lives in known blocks: run `mha_varlen` **without**
    block_table over a contiguous 3-D K/V view built by gathering the referenced
    blocks (the gather is narrow/contiguous copies of exact-shape rows — same
    op class the shim uses, F-M8-P1-2-safe), then write attention out. Costs one
    gather per prefill (≈ prompt bytes, once per request) — negligible vs decode.
  - general path: prefill into a temporary CONTIGUOUS per-sequence scratch cache
    via the existing `paged_caching_`-equivalent (or direct narrow copies), run
    `static-attn`-math (or contiguous `mha_varlen` without table) for the prompt,
    then copy scratch → paged blocks. Decode continues on `mha_kvcache_` unchanged.
Option C2 (python, zero vendor code, immediate): dual-engine composition in the
  BP server — prefill on a shadow STATIC engine instance (proven correct), copy
  its per-layer KV into the paged engine's cache blocks via slot-addressed
  narrow copies (host-orchestrated ic ops), then run decode-only on the paged
  engine. Proves end-to-end viability and fills the BP row today; C1 then
  replaces it cleanly.

Gate for C1/C2: greedy parity vs the static engine **bitwise** on short +
626-token prompts (the decode branch is already bitwise-proven, and prefill now
avoids the provider) → then the BP evalscope leg (`RUN_LEGS=BP`).

## Phase P-D — vendor engagement package (upgrade Ask 4 → actionable)

Ship the vendor: P-A's failure-mode matrix + the C++ minimal repro + the
provider-index sweep result + the mear-235b correlation (same dispatch file,
their layer-0 checkpoint instrumentation, their MetaX n_out>1 garbage precedent)
+ the specific ask: fix FlashAttn@16 varlen-with-block_table on Mars, or export
a device-aware default selection (removing the index-16 hardcode), or expose
their static/contiguous varlen kernel for blockless prefill.

## Phase P-E — cross-worktree hygiene (small, run at freeze time)

- Backport the winning P-A/P-C outcome to mear-235b (they own the 235B paged
  exposure; their checkpoint harness is the natural testbed) and note DSv4's
  separate FlashMLA op family (unaffected by Ask 4; own probe before trusting
  paged DSv4 prefill on Mars).
- Record the final disposition in `notes/README-M9.md` findings ledger
  (F-M9-8a resolution) and the campaign table.

## Order & dependencies

P-B ∥ P-A (both independent; P-B is minutes) → P-A decides: working alternate
index (jump to gate re-run, skip P-C) or confirmed single broken provider →
P-C (C2 first for the campaign row, C1 as the durable fix) → P-D package with
all evidence → P-E.

## Success criteria

1. BP leg fills the BLOCKED cell with correct-output latency (any of: alternate
   index, newer provider, C2 composition, C1 reroute).
2. Vendor receives a one-round-trip-fixable package (P-A matrix + repro).
3. No regression: decode path untouched; static path untouched; all existing
   bitwise gates unaffected (this plan never modifies the decode branch).
