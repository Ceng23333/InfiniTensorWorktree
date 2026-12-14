# M2 evidence log — handle-first facade skeleton + foreign_stream (2026-12-07 evening, tj-112)

Tree: `/private/zenghua/worktrees-xstream-20261207/shim-v3/` · base = M1 freeze ·
spec/plan: `notes/` (reconstructed) · harness: `tests/gate_b_shim_v3.py` (v3 port of the
gate-B differential: same reference format + WATCH list as v0-pattern gate_b_shim.py,
minus coverage-ladder lines, WITH strict capture accounting).

## What M2 delivers
- `infinitorch.nn` — torch-shaped `Module` skeleton: submodule/parameter registration,
  `named_modules()` with torch naming (WATCH-list compatible), torch-semantics
  `load_state_dict` (copy_ casts dtype/device), `bfloat16()`/`float()`, class-level
  `__call__` (harness monkeypatch capture), `Linear`/`Embedding`/`RMSNorm`/`ModuleList`.
- `infinitorch.nn.functional` — heavy ops ic-native on foreign storage: linear (ic GEMM,
  non-contiguous operands materialized per B1-fork), rms_norm (2-D rows rule per B5),
  embedding (ic gather). Bridge-tier (exact-HF float math, documented): rope, softmax,
  mask, silu, residual add, repeat_kv — ic fused `silu_and_mul` deliberately deferred to M4.
- `infinitorch.hf.models.qwen3` — the plan template: `Qwen3Config` (+`Qwen3RotaryEmbedding`,
  `Qwen3Attention`, `Qwen3MLP`, `Qwen3DecoderLayer`, `Qwen3Model`, `Qwen3ForCausalLM`,
  `Qwen3Cache`), mirroring the installed transformers 5.20.2 `modeling_qwen3.py` eager math
  op-for-op (verified against the vendored source). HF file read, not executed.
- `infinitorch.oracle` — differential helpers (np32/diff/logprob_kl) over the bridge.
- `infinitorch.services.foreign_stream` — `foreign_stream_attach()`: the ONLY stream
  mechanism (vendor attach symbol, M0-proven). No sync-pair API exists (G-M1-3 enforced).
- `infinitorch.tensor` additions: free `tensor()`, `rms_norm`/`embedding`/`silu_and_mul`
  ops, `-1` inference in `view`, ic-owner keepalive in `Tensor._keep` (see F-M2-1).

## G-M2 gate verdicts — ALL GREEN (infiniops backend)
| Gate | Verdict | Evidence |
|---|---|---|
| G-M2-1 gate-B differential fp32 | **PASS** | `artifacts/g_m2_gate_b_fp32.json` — worst rel **8.07e-4** (lm_head), logits argmax-eq 1.0, **greedy MATCH 23/23** (7 prompt + 16 new) |
| G-M2-1 gate-B differential bf16 | **PASS** | `artifacts/g_m2_gate_b_bf16.json` — worst rel **9.43e-3** (model.norm ≈ bf16 rounding noise), logits argmax-eq 1.0, **greedy MATCH 23/23** |
| G-M2-2 M1 regression | **PASS** | selftest 13/13 · functional 20/20 · race 0/20 (+attach 0/20) · lifetime PASS · scope 14 files 0 hits (M1+M2 sources) |
| G-M2-3 scope (M1+M2) | **PASS** | all facade/template/stream sources free of the v0 pattern identifiers |
| stream attach | exercised | `services.foreign_stream_attach` callable; race gate attach mode 0/20 |

Per-module worst rels: fp32 ≤ 8.1e-4 across all 13 watched modules; bf16 ≤ 9.4e-3
(embedding + projections **exact 0.0** in bf16; the residue is bf16 rounding in norm/softmax
cast paths). Prefill(7) 33 ms; greedy decode 23 ms/tok fp32, 68-91 ms/tok bf16 (keepalive
pinning + infiniops tiny-shape GEMM — M3 arena / M4 capture own optimization).

## New ledger findings (facade/lifetime class)
- **F-M2-1 (critical, lifetime): ic-owned memory exposed via torch views needs the owner
  shim Tensor alive through EVERY derived view.** The M1 holder registry covered foreign
  memory only; `_keep` pins now propagate through all view constructors (shared list).
  Symptom before the fix: silent garbage downstream of norms — catastrophic in bf16
  (rel ~1e3-1e5), subtle drift in fp32 (8e-2) — **allocator-layout dependent** (fp32 passed
  G-M1 by layout luck; bf16 allocations landed exactly on freed blocks).
- **F-M2-2 (facade): dtype casts must go through `setattr`** — a dict-only `_parameters`
  update left `self.weight` pointing at the stale fp32 tensor: the bf16 model silently ran
  with fp32 weights until the gate caught it.
- **F-M2-3 (harness): differential harnesses must capture via module CALLS** — functional
  bypasses (`_embedding(...)`, `_linear(...)`) silently skip comparisons; the v3 harness
  enforces capture accounting (missing ⇒ FAIL, never a silent skip).
- **F-M2-4 (vendor, non-blocking): mars-torch DLPack rejects kDLCPU** (carried into the
  CPU bridge: numpy/frombuffer views); all torch-side bf16 ops verified GPU==CPU exactly
  (bmm 0.0, softmax 0.0) — the reference's CPU provenance is handled by the bridge, not
  by approximations.

## Rollback
Base for M3 = this freeze (`snapshots/shim-v3-m2.manifest.md5`). M1/M0 snapshots preserved
under `snapshots/`. Vendor hardlink fork untouched (`.objs` rule).
