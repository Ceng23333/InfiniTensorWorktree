# LOCK v2026.12.11-shim-v3-m12-servefair-ni (2026-12-11)

shim-v3 tree frozen after M11.1 (fair matrix, GATE PASSED, reproduced) and M12
(NI-throw discipline, GATE PASSED). Frozen by direct operator request (lock and
publish, 2026-12-11); landing on main is NOT implied by this tag.

Parent tag: v2026.12.10-shim-v3-m10-cptp4 (published as origin/adapt/qwen3-235b-mars
d62a9a7 + docs f8ecb90). Base commit of the ITW repo at freeze: edf074e on the tj-112
pod (the pod repo is behind origin by the two publish commits; the freeze commit is
assembled on the publishing PC on top of origin/adapt/qwen3-235b-mars).

## What this tree carries (vs the m10 tag)

- M11/M11.1 campaign surfaces: BP shim graph pass-through (`BP_ENABLE_GRAPH`), M11.1
  fair-matrix drivers + artifacts (`artifacts/m9/m11_1_*`), leg-campaign/m11.1 result
  notes (fair matrix v2: 15/15 cells sane, CP-TP4 served column 5/5, all gates green).
- M12 NI-throw discipline: `infinitorch/ni.py` (structured ShimNotImplemented + JSONL
  ledger + strict/collect modes, no silent mode), `infinitorch/hf/models/qwen3_moe.py`
  (MoE plan template, bind-multiplicity aware), `tests/m12_moe_ni_gate.py` +
  `tests/run_m12_moe_ni_gate_20261211.sh`, `artifacts/m12/m12_moe_ni_gate_20261211/`,
  `leg-campaign/m12/` notes.

## M11.1 CP-TP4 leg reproduction (2026-12-11 11:01–11:51 +08, host tj-112, cards 4–7)

Independent re-run of the M11.1 gate column (`run_m11_1_cp_tp4_column_20261211.sh`,
label repro): 5/5 cells sane (evalscope rc 0, exact tokens, votes ✔, parity ✔,
0 lazy builds / 0 eager fallbacks). decode p50 ms/tok vs the morning gate run
(regime band ±3–8%): fid128 23.64 vs 25.15 (−6.0%) · in2k_128 27.52 vs 26.86 (+2.4%)
· in2k_512 27.93 vs 28.25 (−1.1%) · in4k_128 31.88 vs 30.52 (+4.5%) · in4k_512
33.07 vs 31.45 (+5.2%) → reproduces within regime. Warm-up economics identical
(202,140 attention graphs/rank at 5,615 positions; 0 lazy builds).

## M12 gate (2026-12-11 12:01–12:02 +08, card-free)

Shim attempt of Qwen3-MoE 30B (A3B) via infinitorch: BIND ok · meta key parity
18,867 = 18,867 (0/0) · collect-mode stage walk 241 throws → **5 unique NI sites**
(moe.router/softmax_topk_route, moe.dispatch/token_expert_scatter_gather,
moe.dispatch/weighted_combine, moe.experts/grouped_gemm_gate_up,
moe.experts/grouped_gemm_down) · AST op closure 13/13 pairs accounted, 0 unaccounted ·
dense strict-mode guard clean. Complete list + development pointers:
`M12-NI-SUMMARY-20261211.md` (also in this directory).

## Tarball + manifest (content-addressing of record)

Tarball (NOT in git — redundant with this tree, per the m10 publishing rule):
sha256 ff2423391ec9ea290a733fcc2d306ab23204f359f621345cb76069e97a433ff0
(21 MB, 1,167 files) on Lustre at worktrees-xstream-20261207/cptp4-tagstage/
v2026.12.11-shim-v3-m12-servefair-ni/<tag>/<tag>.tar.gz. It is a gzipped copy of
the shim-v3/ tree in this directory (nothing else). `<tag>.manifest.md5` (1,167
entries, regenerated FROM the tarball bytes) is committed and verified against the
git index blobs at publish time (the m10 discipline). PRUNE RULE (new vs m10, now
standard): (a) GB-scale diagnostic traces (`tracer_out*`, `workdir/`,
`leg-campaign/*/profile/traces/`) are excluded — diagnostic-only, never verdicts;
(b) model-dir blobs and SYMLINKS under `shim-v3/m8/qwen3-0.6B-1L/` (the m8 test
model) are excluded — the m10 tag carried only the real `config.json`, and this
tag matches that convention (the 5 symlink pointers die on checkout anyway);
weights/tokenizers stay on Lustre.

Result evidence in this directory: `RESULT-M11.1-fairmatrix.md` (fair matrix v2,
assembled) and `M12-NI-SUMMARY-20261211.md`; `RESULT.md` indexes both.

Rollback base for any further change: this manifest. Revert path: git revert of the
freeze commit on origin, or the m10 tree (d62a9a7) re-checked out.

Known caveats carried: M11.1/TP4 numbers are server-internal accounting with
±3–8% run-regime spread; M12 asserts structure/enumeration only (no accuracy or
latency claims; no MoE kernel implemented).
