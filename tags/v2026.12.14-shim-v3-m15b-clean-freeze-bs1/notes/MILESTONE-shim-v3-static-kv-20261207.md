# MILESTONE — shim-v3: fresh-plan client with static-KV (RECONSTRUCTED 2026-12-07 evening)

> **Provenance.** The original v3 spec/plan docs lived in the v3 session's own workspace and
> are not recoverable from the share or any reachable host. This file is a **reconstruction**
> written at the M1 kickoff (takeover session, 2026-12-07 ~19:50 +08) from: the frozen M0
> record (`RESULT.md`, `README-M0.md`), the M0 stub contracts (docstrings in
> `infinitorch/*`), the ported gate harnesses (`tests/gate_b_*.py`), the Dec-5 M1 milestone
> and DESIGN-v2 lineage, the takeover probes on tj-yklw, and the user-stated v3 skeleton.
> Where this file contradicts the lost original, the lost original wins; changes are to be
> re-based explicitly.

## 1. v3 architecture skeleton (user-stated, binding)

Recreate `infinitorch` on a **fresh codebase** and pick only the *necessary bulk* from the
previous stack, **abandoning the v0 shimming pattern**. The three mechanisms v3 decouples
from InfiniLM, and their milestone mapping:

| Mechanism | Decoupled into | Milestone |
|---|---|---|
| **Allocator** | `infinitorch.memory` service (foreign-holder registry → region registration → M3 StaticCache arena) | M1 (registry slice) → M3 |
| **Graph management** | `infinitorch.services.graph` coordinator (registry / lifecycle / stitch per PROPOSAL-graph-management-layer) | M4 |
| **Cross-stream handle** | `infinitorch.services.foreign_stream` — `foreign_stream_attach` is the **only** stream mechanism | M2 |
| **Foreign-handle interface for torch** | `infinitorch` tensor core (M1): `ForeignTensor` POD, zero-copy both directions | **M1 (this milestone)** |

## 2. The v3 pattern — and what it abandons

**Abandoned (v0 pattern, structurally absent in v3 — G-M1-3 greps for these):**
- torch-as-primary-storage facade (every shim tensor a torch view; ic sees `from_blob` of it)
- `infinicore.Tensor` subclass carrying an `owner=` kwarg (per-tensor bookkeeping)
- sync pairs `_pre_native` / `_post_native` and a `set_sync_policy` switch
- coverage tier ladder (`NATIVE_OPS` dispatch, `coverage_report`, strict-tier recording)
- import-time impersonation machinery in the tensor core (Gate-A identity is an M2 concern,
  carried by the plan-template, not by the core)

**v3 pattern:**
- An infinitorch `Tensor` is a view over **any** device memory: ic-owned or foreign
  (torch-allocated), described by the `ForeignTensor` POD
  `{data, nbytes, dtype, device, shape, strides, holder}`.
- **Zero-copy symmetric bridge from day one:** foreign memory in via `C.from_blob` /
  `C.strided_from_blob` on the raw pointer; ic memory out via a shim-built DLPack capsule
  consumed by `torch.utils.dlpack.from_dlpack`. No vendor code changes.
- **No sync pairs.** Ordering is carried by the stream contract proven in M0 (fork build
  serializes same-stream torch/ic; F-2). The optional stream attach
  (`set_aten_stream_to_infinicore`, verified callable in M0) moves to
  `services.foreign_stream` in M2 as the single stream mechanism.
- **Lifetime is a service, not a kwarg:** `infinitorch.memory` keeps the holder (torch
  tensor) alive while any ic view exists; `release()` + strict mode turn use-after-release
  into an exception (G-M1-4). M3 extends the service into the allocator proper (arena,
  `foreign_register_region` per region).

**Vendor facts fixed by the takeover probes (2026-12-07, tj-yklw, fork build):**
- `infinicore.from_torch(t)` **packs**: new pointer per call, not idempotent,
  mutation-invisible → **banned** in v3; the foreign path is `C.from_blob(ptr, …)`.
- `C.from_blob` / `C.strided_from_blob` are zero-copy and mutation-visible (P1/P2).
- DLPack capsule route (kDLCUDA=2, bf16 code 4/16) is zero-copy, both directions (P3/P4).
- Native out-variants `C.{add_,mul_,matmul_,…}` take C-level tensors; fp32 foreign matmul
  was **bit-exact** vs torch (P6); bf16 foreign ops correct (P5).
- `context.retain_external(ptr, nbytes)` + `start/stop_graph_recording` accept foreign
  operands (P7) — M4 de-risked early.
- ic `empty` is **not zeroed** (carried from Dec-5 A6); bf16 has no `to_numpy` bridge.

## 3. Milestone ladder

| M | Scope | Gate | Status |
|---|---|---|---|
| M0 | fresh-tree harness + test port; stream contract; bands | G-M0-1/2/3 | **frozen 18:13** (RESULT.md) |
| **M1** | **tensor core on foreign handles** (POD, zero-copy ×2, lifetime service, selftest) | **G-M1** | **this takeover** |
| M2 | handle-first facade skeleton (`nn.modules.Module`, `hf.models.qwen3` plan-template, `oracle`) + `services.foreign_stream` (attach) | G-M2 | — |
| M3 | static-KV memory service: ic-owned arena, `foreign_register_region` per region, append-at-t; alloc-census + KV-oracle ports (F-1) | G-M3 | — |
| M4 | graph coordinator (registry/lifecycle/stitch); **F-6 diagnosis** (hybrid band +11/+12); teardown-crash fix starts (F-3, must close by M4-6) | G-M4 | — |
| M5 | integration: bands vs frozen 82±2, golden qs parity (Dec-5 shim-leg refs) | G-M5 | — |
| M6 | hardening: teardown ×20 exit 0, Gate D′ (100 % tier-① decode + replay ≥1.5× eager-shim) | G-M6 | — |

**F-5 resolution (recorded at this kickoff):** `gate_b_shim.py` stays **RED for the right
reason through M1** (its facade imports do not exist yet — that is M2 scope). The M1
"13/13 selftest" is the **tensor-core primitive selftest** (`infinitorch.selftest`,
13 checks), not the facade gate. The facade lands handle-first in M2 on top of the M1 core.

## 4. G-M1 gates

| Gate | Definition |
|---|---|
| **G-M1-1** functional differential | {foreign, ic-owned} × {fp32, bf16} × {contiguous, strided} × {add, mul, matmul}: native out-variant ops vs pure-torch references. fp32 elementwise **bit-exact**; fp32 matmul max\|d\| recorded (target 0; tolerate only vendor-fp32 class); bf16 exact via fp32 upcast (small-shape tol). `to_torch`/`from_torch` zero-copy: **pointer identity + mutation visibility both directions** |
| **G-M1-2** ordering on foreign memory | 20 trials torch-write → ic-op → torch-read **without any sync pair**: 0 racy, with and without the stream attach |
| **G-M1-3** scope gate | tokenize M1-owned sources, strip comments/strings: `owner`, `set_sync_policy`, `_pre_native`, `_post_native`, coverage-ladder identifiers **structurally absent** |
| **G-M1-4** lifetime | strict mode: use-after-release **raises**; holder kept alive by the service while registered; 500 alloc/op/free cycles leave `memory_stats` and registry stats clean (no leak) |
| **G-M1-5** selftest | `infinitorch.selftest()` — **13/13** on mars:0 |
| G-M1-6 (bonus) | capture retention probe on foreign operands (`retain_external` + record; P7 already green — full coordinator is M4) |

**Rollback rule:** M1 is closable only by G-M1; on failure, roll back to the M0 snapshot
(`snapshots/shim-v3-m0.manifest.md5`, 18:13). The vendor worktree is never relinked
(`.objs` rule); the hardlink fork baseline stays in `snapshots/ginv2-baseline.md5`.

## 5. Environment contract

- `env_v3.sh` at the share root (F-4: bare `env_xstream.sh` puts v0 first on PYTHONPATH).
- v0 reference tree `../infini-torch-shim/` is read-only provenance — "necessary bulk" is
  picked by hand into v3 (cuda.py port; oracle/selftest *semantics*), never imported.
- Gate B reference refs: `refs/parity_{qs,long}.json` (M2 anchors, G-INV-1).
