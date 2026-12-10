# PLAN — shim-v3 execution (RECONSTRUCTED 2026-12-07 evening, M1 kickoff)

> Reconstructed alongside `MILESTONE-shim-v3-static-kv-20261207.md` (same provenance note
> applies). This is the takeover session's working plan for M1 and the skeleton ladder after it.

## M1 execution — tonight (2026-12-07, tj-yklw)

Primitives already validated by takeover probes (`/tmp/probe_m1_api.py`, P1–P7 all green):
zero-copy `from_blob`/`strided_from_blob`, DLPack `to_torch` both directions, bf16, fp32
foreign matmul bit-exact, `retain_external`+record on foreign operands, vendor `from_torch`
packs (banned).

| # | Step | Artifact |
|---|---|---|
| 1 | Spec + plan reconstructed into `notes/` | these files |
| 2 | `infinitorch/tensor.py` — `ForeignTensor` POD, `Tensor` (raw-C-tensor core), `from_blob`, `from_torch` (zero-copy), `to_torch` (DLPack), views over C ops, native `add/mul/matmul` helpers | `infinitorch/tensor.py` |
| 3 | `infinitorch/memory/__init__.py` — holder registry: `register/release/require_live`, `foreign_register_region`, strict mode, stats | `infinitorch/memory/__init__.py` |
| 4 | `infinitorch/cuda.py` — v0 port (pattern-neutral torch.cuda stand-in with ic device coupling) | `infinitorch/cuda.py` |
| 5 | `infinitorch/selftest.py` — 13 tensor-core checks | `infinitorch/selftest.py` |
| 6 | `infinitorch/__init__.py` — M1 exports (stubs → real; `reset_coverage` keeps directed error) | `infinitorch/__init__.py` |
| 7 | Gates: `tests/g_m1_{functional,race,scope,lifetime,capture_probe}.py` | `tests/` |
| 8 | Run all gates on tj-yklw under `env_v3.sh`; JSON evidence → `artifacts/` | `artifacts/g_m1_*.json` |
| 9 | Freeze: `README-M1.md` (evidence log), `RESULT.md` (gate verdicts), `snapshots/shim-v3-m1.manifest.md5` | freeze set |

## Gate → test mapping

- G-M1-1 → `g_m1_functional.py` (differential matrix + zero-copy symmetry)
- G-M1-2 → `g_m1_race.py` (20× no-sync-pair trials, attach on/off)
- G-M1-3 → `g_m1_scope.py` (tokenize, strip comments/strings, forbidden identifiers)
- G-M1-4 → `g_m1_lifetime.py` (strict raise, holder retention, 500-cycle leak check)
- G-M1-5 → `infinitorch.selftest()` (13/13)
- G-M1-6 → `g_m1_capture_probe.py` (bonus, non-blocking)

## Ladder after M1 (skeleton mapping)

- **M2 facade + stream**: handle-first `nn.modules.Module` + `hf.models.qwen3` plan-template
  (read-don't-execute the HF file) + `oracle` port; `services.foreign_stream` with
  `foreign_stream_attach` as the only stream mechanism; `gate_b_shim` goes green here
  (F-5 resolution). Gate: gate_b differential + qs golden parity anchors.
- **M3 allocator**: ic-owned StaticCache arena, `foreign_register_region` per region,
  append-at-t; alloc-census + KV-oracle ports (F-1 close).
- **M4 graph coordinator**: registry/lifecycle/stitch; F-6 (hybrid +11/+12) diagnosis with
  coordinator-owned capture; teardown fix (F-3) closes by M4-6.
- **M5**: bands vs 82±2, golden parity, Gate D′ premises.
- **M6**: teardown ×20 exit 0; D′ (tier-① decode + replay ≥1.5× eager-shim).

## Standing risks / notes

- Mars teardown noise (`bad ptr` HCR lines, G-INV-3 double-free) appears at process exit —
  results-before-exit discipline (M0 practice) stays until M4-6 fixes it.
- `from_torch` name collision: shim's zero-copy `from_torch` deliberately shadows the
  vendor's packing one; documented in the tensor-core docstring.
- DLPack capsule structs are process-lifetime retained (no deleter) — bounded by view count;
  M3's arena ownership will replace the keepalive policy for KV-scale usage.
- The original v3 session may return — `TAKEOVER-20261207.md` at the tree root is the
  collision marker; read it before mutating.
