# RESULT — freeze v2026.12.11-shim-v3-m12-servefair-ni (2026-12-11, host tj-112)

Two campaigns closed inside this tree; see the indexed notes:

1. **M11.1 — served graph fair (GATE PASSED, reproduced).** Fair matrix v2
   (all served legs graph-enabled + CP-TP4 served column), 15/15 cells sane;
   independent CP-TP4 column reproduction 5/5 sane, all deltas within the
   ±3–8% regime band → reproduces.
   → `RESULT-M11.1-fairmatrix.md` (full tables, provenance, integrity sections)
2. **M12 — not-implemented throw discipline (GATE PASSED).** Structured NI
   throws + ledger in the infinitorch shim, gated by the Qwen3-MoE 30B shim
   attempt: 5 unique NI sites, 241 throws, AST closure 13/13, dense guard clean.
   → `M12-NI-SUMMARY-20261211.md` (the complete NI list + development pointers)

Lock details, tarball sha256, manifest discipline, prune rule, rollback path:
`LOCK-v2026.12.11-shim-v3-m12-servefair-ni.md`.
