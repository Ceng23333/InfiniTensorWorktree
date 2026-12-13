# RESULT index — v2026.12.14-shim-v3-m15b-ff-m4-aringraph

- `LOCK-v2026.12.14-shim-v3-m15b-ff-m4-aringraph.md` — the freeze record (reproduction numbers, prune rule,
  publish runbook). THE file of record.
- `shim-v3/profile/MILESTONES-shim-tp4-8b-rearm-20261213.md` — the full FF
  history: FF-M1b RESOLVED, FF-M2c + FF-M3 RESOLVED, FF-M4 AR-in-graph.
- `shim-v3/profile/FINDINGS-shim-tp4-8b.md`, `STATUS-shim-tp4-8b.md` — the
  2026-12-14 findings + state.
- `shim-v3/profile/levers/L-tp4/{shim_engine,vllm_compat_il}.diff` — the
  lever diffs vs the pre-FF orig.
- `probes/ar_cap_probe{2,3,4}.py` — the AR-in-capture proofs (v2: single AR
  executes at replay; v3: 36/36 at scale; v4: dedicated captured PG keeps
  eager collectives sane).
- `v2026.12.14-shim-v3-m15b-ff-m4-aringraph.tar.gz` + `v2026.12.14-shim-v3-m15b-ff-m4-aringraph.manifest.md5` — the content-addressed snapshot
  (sha256 4c94d602bf45561e550050abd0996e5e84487bcec7b76dc3e3655b28823534db).
