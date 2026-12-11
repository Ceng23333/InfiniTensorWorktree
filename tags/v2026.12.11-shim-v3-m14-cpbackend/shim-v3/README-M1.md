# M1 evidence log — tensor core on foreign handles (2026-12-07 evening, tj-112, takeover session)

Tree: `/private/zenghua/worktrees-xstream-20261207/shim-v3/` · spec/plan (reconstructed):
`notes/MILESTONE-shim-v3-static-kv-20261207.md`, `notes/PLAN-shim-v3-execution-20261207.md` ·
provenance of the reconstruction is in the spec header · takeover marker: `TAKEOVER-20261207.md`.

## Design delivered
- `ForeignTensor` POD `{data, nbytes, dtype, device, shape, strides, holder}` — the
  foreign-handle interface for torch; regions (base ptr) are the registry keys.
- `Tensor` — view over any device memory (raw C-level tensor + provenance); views share the
  region record; no vendor python wrapper in the core (that wrapper exists to carry per-tensor
  ownership — the v0 mechanism v3 drops).
- Zero-copy symmetric bridge: foreign in via `C.from_blob` / `C.strided_from_blob`; ic memory
  out via shim-built DLPack capsules (`torch.utils.dlpack.from_dlpack`); host memory out via
  numpy/frombuffer views (the mars torch wheel's DLPack consumer rejects kDLCPU — F-M1-5).
- Lifetime service `infinitorch.memory`: register/release/require_live,
  `foreign_register_region` (M3-facing name), strict mode, stats. The allocator decoupling
  from InfiniLM begins here.
- Native out-variant ops on the core: `add` / `mul` / `matmul` (+ `empty`, `from_numpy`).
- `cuda.py` — pattern-neutral v0 port (necessary bulk); `selftest` — 13 tensor-core checks.

## Gate evidence (all run under `INFINILM_MARS_GEMM_BACKEND=infiniops` — see F-M1-1/2/3)
| Gate | Verdict | Evidence |
|---|---|---|
| G-M1-1 functional | **PASS** | `artifacts/g_m1_functional.json` — 20 cases, 0 failed: {foreign, ic-owned} × {fp32, bf16} × {contig} × {add, mul, matmul} vs pure-torch refs (fp32 elementwise + matmul bit-exact 0.0; bf16 exact); zero-copy symmetry: ptr identity + mutation visibility both directions; foreign `out=` correct; cpu bridge correct |
| G-M1-2 ordering | **PASS** | `artifacts/g_m1_race.json` — 20 trials torch-write → ic-op → torch-read **with no sync pairs**: 0/20 raced plain, 0/20 with the stream attach |
| G-M1-3 scope | **PASS** | `artifacts/g_m1_scope.json` — 5 M1-owned files tokenized, comments/strings stripped: 0 hits for the v0 pattern identifiers |
| G-M1-4 lifetime | **PASS** | `artifacts/g_m1_lifetime.json` — strict use-after-release raises (incl. view-of-released); holder retained by the service after caller drops it; re-registration replaces; 2000 alloc/view/free cycles: alloc=free=2000, live 0→0 |
| G-M1-5 selftest | **PASS** | 13/13 on mars:0 (`infinitorch.selftest()`) |
| G-M1-6 capture (bonus) | **PASS** | `artifacts/g_m1_capture_probe.json` — foreign operands retained + recorded; eager-after-recording bit-correct (0.0) under infiniops |

## Findings (new ledger entries, all pinned 2026-12-07 on the fork build)
- **F-M1-1 (B1-fork): the ATen-bridge GEMM backend drops operand strides.** Raw `C.matmul_`
  on a transposed foreign view equals the stride-drop reference **exactly** (max\|d\| = 0.0);
  under `infiniops` the same call matches the correct torch reference (5.9e-3 = fp32
  rounding). v0's W7 evidence ("strided views read correctly") does **not** reproduce on this
  build for the aten-bridge backend. Shim discipline: `matmul` materializes non-contiguous
  operands ic-side (one sanctioned copy) — correct on both backends.
- **F-M1-2: ATen-bridge bf16 GEMM dtype confusion.** With all-bf16 operands (verified at C
  level: operand+out all BFLOAT16), `C.matmul_` raises `expected mat1 and mat2 to have the
  same dtype, but got: c10::BFloat16 != float` after fp32 GEMMs ran earlier in-process.
  Absent under `infiniops`. Consequence: **shim suites run under
  `INFINILM_MARS_GEMM_BACKEND=infiniops`** (campaign-standard anyway).
- **F-M1-3: "capture poisons eager" (Dec-6 defect class) is ATen-bridge-bound too.** Under
  the default backend: graph records on foreign operands but the next eager matmul returns
  garbage (max\|d\| = 162.6). Under `infiniops`: record → eager is bit-correct (0.0).
  Strengthens `VENDOR-REPORT-infinirt-20261206.md` evidence for the aten bridge; M4
  coordinator still owns capture discipline.
- **F-M1-4: vendored `infinicore.from_torch` PACKS** — new pointer per call, not idempotent,
  mutation-invisible (snapshot copy). Banned in v3; the shim's zero-copy `from_torch`
  deliberately shadows the name.
- **F-M1-5: the mars torch wheel's DLPack consumer rejects kDLCPU** (`Unsupported
  device_type: 0`) — host memory bridges via numpy/frombuffer views instead; accelerator
  memory via kDLCUDA capsules (bf16 = code 4/bits 16, verified bit-exact round-trip).
- **F-M1-6: teardown HCR `bad ptr` noise persists** (the known G-INV-3 class, unchanged,
  fix stays gated to M4-6; results-before-exit discipline maintained).

## Rollback
This snapshot's base is the M0 freeze (`snapshots/shim-v3-m0.manifest.md5`, 18:13); the M0
stub sources are additionally preserved in `snapshots/shim-v3-m0/infinitorch-m0-stubs/`.
The vendor hardlink fork remains untouched (`.objs` rule; `snapshots/ginv2-baseline.md5`).
