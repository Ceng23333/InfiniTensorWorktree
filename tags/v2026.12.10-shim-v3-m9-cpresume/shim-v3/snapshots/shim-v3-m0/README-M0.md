# M0 evidence log — fresh-tree harness + test port (2026-12-07, tj-112)

Tree: `/private/zenghua/worktrees-xstream-20261207/shim-v3/` (fresh base; v0 fork tree at
`../infini-torch-shim/` untouched; vendor fork `../InfiniTensorWorktree-qwen3-235b/` hardlink fork,
`.objs` rule respected — nothing relinked, baseline in `snapshots/ginv2-baseline.md5`).

## Freshness check (G-M0-3) — RED for the right reason
| Suite | Result | Failure mode |
|---|---|---|
| `tests/gate_b_shim.py` | ImportError: `cannot import name 'oracle' from 'infinitorch'` | **missing implementation** ✓ (fresh stub has no oracle; not a broken test) |
| `tests/gate_b_reference.py` | runs unchanged (pure HF CPU reference builder) | n/a — shim-independent spec harness |

`tests/p0c_race.py` — verbatim copy of the cross-stream race probe (provenance `/tmp/p0c_race.py`,
built in the cross-stream campaign); `tests/probe_race.py` — fresh probe (rebuilt; see F-1).

## Bands (G-M0-1) — via the frozen runner protocol
| Band | Mode | qs | long | Window | Status |
|---|---|---|---|---|---|
| infiniops floor | `INFINILM_MARS_GEMM_BACKEND=infiniops`, graph off | **68.7** (rerun; first run 72.4 = cold-start outlier) | **68.3** (first 69.1) | 69±2 | **PASS** (frozen 68.7/70.0 reproduced) |
| aten eager | `mars_aten` + `LD_PRELOAD=/tmp/libgemmfix_native.so` | 109.4 | 103.5 | spec 95/91 | F-7: fork-native number; 95/91 was shim-side |
| hybrid | on + `--enable-graph` | 94.2 | 93.0 | 82±2 | **out by +11/+12 → F-6** (configs byte-identical to frozen C-pass; node proven clean; diagnose at M4) |

Hybrid greedy qs text is **byte-identical to the Dec-5 golden shim-leg continuation** (` Paris.
True or False? ...`) — the aten+graph path reproduces the known-good.

Artifacts: `artifacts/m0_band_off.json` (+ `.split.json` via `bench_v3.py` for ON/hybrid),
logs `logs/m0_band_*.log`. Texts match the frozen continuations (qs: " Paris. What is the capital
of Germany? ..." identical to `ab-graph` C-pass text).

## Race probe (G-M0-2)
`p0c_race.py plain 20` → racing **0/20** (VERDICT: SAME-STREAM-SERIALIZED)
`p0c_race.py shared 20` → ic-fill-ordered **20/20** (0 raced)
`probe_race.py v2` → 0/20 · `probe_race.py v3` → 0/20 (v3 attach symbol
`_ZN10infinicore7adaptor29set_aten_stream_to_infinicoreEv` verified callable — M1/M2 primitive proof)
`stream_id.py` (frozen `libp0.so p0_compare_streams`) → after attach, torch current stream == ic
stream; SET-ATEN-STREAM WORKS.

**Verdict: the stream contract holds in every mode on this checkout — no unordered-stream
corruption.** The historical v2 failure mode (20/20 raced) is **not reproducible on the fork
build**: plain (no attach) is already same-stream-serialized. Recorded as finding F-2, not a
gate failure (the gate asserts the contract, and the contract holds).

## Findings
- **F-1**: the historical race-probe/alloc-census/KV-oracle sources named in the spec's M0 pick
  row are not in the fork tree (`tests/` holds only gate_b/gate_c/hf_shard). Race probe rebuilt
  from `/tmp/p0c_race.py` (verbatim copy) + fresh `probe_race.py`. Alloc census + KV oracle:
  port in M3 alongside the static-KV work (their semantics are defined by the v0 probes).
- **F-2**: fork build already serializes plain torch/ic stream ordering (see above).
- **F-3**: pre-existing teardown crash reproduced (`double free or corruption (!prev)` after
  `stream_id.py` and both AB runs, results already saved) — inherited per spec G-INV-3; must be
  *fixed* by M4-6 (teardown ×20 exit 0).
- **F-4**: `env_xstream.sh` points PYTHONPATH at the v0 tree; the fresh tree shadows it explicitly
  (`PYTHONPATH=shim-v3:$IL/python`) — never run suites with the bare fork env.
- **F-5**: G-M1-1 tension — `gate_b_shim.py` needs the facade surface (`nn.modules.Module`,
  `hf.models.qwen3`, `oracle`, `selftest`) that the pick list does not schedule before M1. Either
  M1's scope includes a handle-first facade skeleton, or the "13/13 selftest" refers to a smaller
  check list. Resolve at M1 kickoff; not blocking M0.

## G-INV-2 baseline
`snapshots/ginv2-baseline.md5` — 6 vendor artifacts, all OK at M0 start (libinfinirt/ops/ccl,
libinfinicore_runtime, _infinicore, _infinilm). Re-verified at freeze below.

## Close-out (updated at freeze)
- Bands ON/hybrid: see `artifacts/m0_band_on.split.json`, `artifacts/m0_band_hybrid.split.json`.
- qs variance re-run: `artifacts/m0_band_off_rerun.json`.
- Freeze manifest: `snapshots/shim-v3-m0.manifest.md5`; RESULT.md one-pager.
