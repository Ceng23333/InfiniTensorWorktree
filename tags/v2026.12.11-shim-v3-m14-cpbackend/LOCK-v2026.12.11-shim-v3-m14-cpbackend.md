# LOCK v2026.12.11-shim-v3-m14-cpbackend (2026-12-11)

shim-v3 tree frozen after M14 (the `captured_tp` engine backend — the CP
captured-TP4 path as an EXPLICIT underlying engine of the infinitorch shim,
GATE PASSED with all six stages green). Locked by direct operator request
("publish"). Parent tag: v2026.12.11-shim-v3-m13-stdnaming (Lustre tag
stage + manifest; the git freeze commit of the m13 tag was published as
origin/adapt/qwen3-235b-mars 6c83ceb + docs 76536aa from the publishing PC —
tj-112 has no git; the m14 git commit is likewise left to the publishing PC).

## What this tree carries (vs the m13 tag)

- `infinitorch/backends/captured_tp.py` — the engine object (adapter-only;
  the frozen `vendored_vllm/m9_tp4_captured.py`, md5 `961917921f…`, is
  verified at attach and UNMODIFIED per the m10–m12 frozen-module rule).
  Lifecycle: `attach(hf_dir, cards, max_len)` → `warm(positions)` →
  `generate(input_ids, max_new_tokens)` → `stats()` → `release()`.
  `model.generate()` untouched; NO `backend=` kwarg (operator review:
  construction concern, not per-call). F-M9-13: one engine per process.
- `infinitorch/backends/__init__.py` — `cp_tp4 = captured_tp` legacy alias
  (the M13 mapping-table row).
- `infinitorch/ni.py` — `require_engine(...)`: attach-time structured
  declines (`ShimNotImplemented` surface `"engine"`): MoE × captured_tp,
  <4 cards, non-dense template, arena overflow, second-instance attach;
  the (dense, cpu) decline reuses the M13 device gate (surface `"device"`).
- W2 sharded-loader check: per-rank key parity (0 missing / 0 unexpected) +
  253/253 reconstruction checksums (concat of rank shards == whole
  checkpoint tensor, fp32-byte sha256). W3 bind audit: AST inventory of the
  HF modeling file vs the TP4Rank plan (benign allowances: `rotary_emb`,
  the ForCausalLM→Model holder); drift fails loudly at attach.
- `tests/m14_gate_engine.py` (declines / bind / ladder) +
  `tests/run_m14_gate_20261212.sh`; artifacts
  `artifacts/m14/m14_cp_backend_gate_20261212/`;
  `notes/RESULT-M14-cpbackend-20261211.md`;
  QUICKSTART Example 4 (the engine recipe).

## Gate evidence (all PASS; driver run 16:43–17:38 +08, host tj-112)

- G-A/G-E declines + ledger: (MoE × captured_tp) → `engine/moe`,
  (dense, 1 card) → `engine/cards`, (dense, cpu) → `device/cpu`; rows
  deduped in the NI ledger; `generate()` never invoked on a failed attach.
- G-D R1 CP-shimming leg (J1 acceptance), engine.generate() ladder vs the
  M11.1 served column (±8% band), 10 reqs/cell, exact tokens, votes ✔,
  parity ✔, **0 lazy builds**: fid128 **24.51** (25.15), in2k_128 **28.21**
  (26.86), in2k_512 **29.58** (28.25), in4k_128 **31.54** (30.52),
  in4k_512 **33.37** (31.45) — 5/5 in band; 201,960 attn graphs/rank at the
  5.6k position, 0 eager fallbacks. Server-internal accounting (rank-0
  decode-loop wall / nsteps).
- G-F R2 InfiniLM-native leg (production entry, cards 0–3, client-side
  accounting family — never compared numerically against G-D): probe p50
  **27.11** ≤ 31.89 band (M11 A/B graph-on anchor 28.99 × 1.10), 10/10,
  0 errors, 1280 tok.
- Both legs remain ON DEMAND: R1 via `captured_tp.attach(...)` (QUICKSTART
  Example 4), R2 via the G-F invocation; host sequencing markers
  `logs/m14/M14_CP_PHASE_DONE` / `M14_BPPROD_ON_DEMAND_DONE`.

## Tarball + manifest (content-addressing of record)

Tarball (NOT in git): sha256
`901b50f2d49dc9abe9e72e5ad003da35962d555db53f4045be52c904eeefbe04`
(34 MB tree, 1,208 files) on Lustre at
worktrees-xstream-20261207/cptp4-tagstage/v2026.12.11-shim-v3-m14-cpbackend/
<tag>/<tag>.tar.gz. `<tag>.manifest.md5` (1,208 entries, regenerated FROM
the tarball bytes) is the verification of record. PRUNE RULES (as in m12):
tracer_out*/workdir/leg-campaign/*/profile/traces/ and model-dir
blobs/symlinks stay on Lustre.

Result evidence in this directory: `RESULT-M14-cpbackend.md`,
`gate_result.json`, `g_d_ladder.jsonl`, `g_a_declines.json`,
`g_b_g_c_bind.json`, `g_f_probe.json`.

Rollback base: this manifest; revert path = revert of the freeze commit on
origin once published, or re-checkout of the m13 tag stage. Ship/retag
decisions remain human per house rules.
