# LOCK v2026.12.11-shim-v3-m13-stdnaming (2026-12-11)

shim-v3 tree frozen after M13 (standard-form naming cleanup, GATE PASSED with all
three scenario reproductions). Frozen by direct operator request (the M13 mandate
includes lock + publish). Parent tag: v2026.12.11-shim-v3-m12-servefair-ni
(published as origin/adapt/qwen3-235b-mars 6c83ceb + docs 76536aa).

## What this tree carries (vs the m12 tag)

- Standard-form naming (M13): `INFINITORCH_*` config namespace across the shim
  package and gate entry points; legacy names (`IT_*`, `M12_*`, `SHIM_V3`) kept
  as silent aliases; `os` import hygiene in both plan templates. Mapping table:
  `leg-campaign/m13/MILESTONE-M13-STANDARD-NAMING-20261211.md`.
- Device support standard form: `ni.SUPPORTED_DEVICES` + `ni.require_device()`;
  both `from_modeling_file*` entries validate `device=` FIRST — unsupported
  (model, device) pairs are declined with the structured ShimNotImplemented.
- `notes/QUICKSTART-infinitorch.md` — the quick start doc with 3 runnable
  examples (HF-shim perf / vLLM-shim perf / NI decline), standard-form config
  reference.
- Gate artifacts: `artifacts/m13/m13_std_naming_gate_20261211/` +
  `tests/m13_decline_check.py` + `tests/run_m13_gate_20261211.sh`;
  `leg-campaign/m13/` notes.

## Gate evidence (all PASS; driver run 13:11:17–13:15:52 +08)

- S1 shim HF model (InfiniLM shim server, Qwen3-8B, graph ON, fid128): decode
  p50 **18.98 ms/tok** vs history graph-on 20.06 (band ≤ 21.66) — the
  better-than-history perf reproduced (eager history 34.14); rc 0, 10/10, 1280
  tok, enable_graph_compiling true.
- S2 shim vLLM model (vendored mars vLLM, TP4, enforce_eager=false, fid128):
  decode p50 **6.77 ms/tok** vs history 6.82 (±8% band) — historical perf
  reproduced; rc 0, 10/10, 1280 tok.
- S3 NI decline: (Qwen3-MoE 30B, cpu) and (dense, cpu) declined at the API with
  structured ShimNotImplemented [device/cpu] before any compute; (moe, mars)
  proceeds and its sites stay structured (moe.router/softmax_topk_route).

## Finding F-M13-1 (pre-existing, renames exonerated)

`tests/g_m4_replay_decode.py` fails parity on the current lineage (captured
tokens degenerate to one repeated id; 41 segments vs 32 in the Dec-8 artifact).
A/B on the PRE-M13 tree (m12 tag snapshot) reproduces the identical failure
(eager 82.3 / replay 3.5 / parity False vs current 82.4 / 3.5 / False) — the
M13 renames are behavior-neutral; the break predates M13. Follow-up: bisect
CapturedStaticDecoder (pre_attn/tail segments are the newcomers vs the M4-era
32-segment layout, last PASS g_m4_fixed8.json Dec 8).

## Tarball + manifest (content-addressing of record)

Tarball (NOT in git): sha256 fb1b3d0fd04d3964345c128fa12d137f7fb43f0bef118d8d0882a26ad77be4ac
(33 MB tree, 1,184 files) on Lustre at worktrees-xstream-20261207/cptp4-tagstage/
v2026.12.11-shim-v3-m13-stdnaming/<tag>/<tag>.tar.gz. `<tag>.manifest.md5`
(1,184 entries, regenerated FROM the tarball bytes) is committed and verified
byte-exact against the git index blobs at publish time (m10/m12 discipline).
PRUNE RULES (as in m12): tracer_out*/workdir/leg-campaign/*/profile/traces/ and
model-dir blobs/symlinks (m8/qwen3-0.6B-1L; only the real config.json carried)
stay on Lustre.

Result evidence in this directory: `RESULT-M13-stdnaming.md`,
`RESULT-M11.1-fairmatrix.md`, `M12-NI-SUMMARY-20261211.md`.

Rollback base: this manifest; revert path = revert of the freeze commit on
origin, or re-checkout of the m12 tree (6c83ceb). Ship/retag decisions remain
human per house rules.
