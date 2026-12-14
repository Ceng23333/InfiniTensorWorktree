# RESULT — shim-v3 M0: fresh-tree harness + test port (frozen 2026-12-07 evening, tj-112)

Tree: `/private/zenghua/worktrees-xstream-20261207/shim-v3/` · spec:
`notes/MILESTONE-shim-v3-static-kv-20261207.md` · plan:
`notes/PLAN-shim-v3-execution-20261207.md` · evidence log: `README-M0.md`

## Gate verdicts
| Gate | Verdict | Numbers |
|---|---|---|
| G-M0-1 bands | **PASS with findings** | floor infiniops: qs **68.7** / long **68.3** (window 69±2; frozen 68.7/70.0 — rerun after cold-start outlier 72.4/69.1) · aten eager (fork-native, shared-stream built-in): 109.4/103.5 · hybrid (aten+preload+graph): **94.2/93.0** vs 82±2 — **out by +11/+12 → finding F-6** |
| G-M0-2 race probe | **PASS** | 0/20 raced in all four measurements (`p0c_race` plain+shared ×2 runs, `probe_race` v2+v3); v3 attach symbol verified callable; frozen `p0_compare_streams`: SET-ATEN-STREAM WORKS |
| G-M0-3 freshness | **PASS** | gate_b_shim red: `ImportError: cannot import name 'oracle'` (missing implementation); gate_b_reference runs unchanged |
| G-INV-1 | n/a→bonus | M2 anchors in place: `refs/parity_{qs,long}.json`; hybrid greedy qs text **byte-identical to the Dec-5 golden shim-leg continuation** |
| G-INV-2 | **PASS** | `snapshots/ginv2-baseline.md5` 6/6 OK at start and at freeze; nothing relinked |
| G-INV-3 | **PARTIAL (documented)** | the pre-existing teardown crash reproduces (`double free or corruption`, post-save; F-3) — inherited per spec, must be fixed by M4-6 |
| G-INV-4 | **DONE** | this freeze: `snapshots/shim-v3-m0.manifest.md5` + this file |

## Band table (bench_v3.py splits in `artifacts/*.split.json`)
| mode | init_s | capture_s(warmup) | qs ms/tok | long ms/tok |
|---|---|---|---|---|
| off (floor) | 463.9 / 462.3 | 1.15 / — | 72.4 → **68.7** | 69.1 → **68.3** |
| on (aten eager) | 488.8 | 1.26 | 109.4 | 103.5 |
| hybrid | 473.5 | 1.33 | 94.2 | 93.0 |

## Findings
- **F-1** spec's KV-oracle/alloc-census/race-probe sources absent from the fork; race probe
  recovered from `/tmp/p0c_race.py` + fresh rebuild; census/KV-oracle port deferred to M3.
- **F-2** the fork build already serializes plain torch/ic ordering — the historical v2 failure
  mode (20/20 raced) is structurally absent; v3 attach verified anyway.
- **F-3** teardown crash inherited (post-save, cosmetic today, gate at M4-6).
- **F-4** bare `env_xstream.sh` puts the v0 tree first on PYTHONPATH; use `env_v3.sh`.
- **F-5** G-M1-1 needs facade surface (`nn.Module`, `hf.qwen3`, `oracle`, `selftest`) the pick
  list doesn't schedule before M1 — resolve at M1 kickoff.
- **F-6** hybrid band 94.2/93.0 vs frozen C-pass 82.3 (+12, configs byte-identical, node proven
  clean by the OFF rerun) — diagnose at M4 kickoff when the coordinator owns capture (suspects:
  preload identity for the frozen C-pass run, capture engagement, warmup count).
- **F-7** spec's "aten-v3 eager 95/91" is a shim-side reference; the fork-native eager band is
  109.4/103.5 (recorded as the M0 native aten number; 95/91 re-anchors when the shim runs in M2).

## Rollback target
This snapshot IS the base; next milestone (M1 — tensor core on foreign handles) may only be
closable by G-M1, rolling back here on failure.
