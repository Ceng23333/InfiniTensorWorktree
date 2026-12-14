# LOCK v2026.12.14-shim-v3-m15b-clean-freeze (2026-12-14)

shim-v3 tree frozen under the TIERED-TRACKING freeze convention (first use; the
m12 prune rule generalised and enforced by default-deny gitignore): TRACKED =
code + tests + drivers + specs + docs + results/ (ledger + run summaries);
IGNORED = raw artifacts, logs, step traces, generated/ runconf; EVIDENCE =
freeze tarball (release of record, sha256 below). Parent tag:
v2026.12.14-shim-v3-m15b-ff-m4-aringraph (UNCHANGED — no tag rewrite; this
freeze rides it as the next commit on adapt/qwen3-235b-mars).

## Verdict (reproduction on this tree)

GG-M3 io-length ladder, run on THIS tree at freeze time (GENERIC arm,
`INFINITORCH_M15_TP_CAPTURE=1 INFINITORCH_M15_TP_GENERIC=1`, TP4 cards 0–3):
**34 of 36 generic cell-observes PASSED** — every pass carries sanity
(10 req / 0 err / expected tokens) + R-H′ genuine-4-rank proofs; wall p50
flat **17.26–17.81 ms/tok across the entire 12-cell matrix**
(128/512/1024/2048-in × 128/512/1024-out; medians per cell in
`artifacts/gg/ladder_20261214/rows.jsonl` — evidence layer; verdict
distillation into `results/ledger.jsonl` happens at GG-M4). Wall recorded
DIAGNOSTICALLY (minimal-smoke directive: sanity + proofs are the gate; no
band gate). Plus the serve-surface gate live capture: Qwen3-MoE 30B through
the productive entry declines with the kernel/feature list holding **0 MiB**
on every card (`artifacts/gg/serve_surface_20261214/`), CPU-only checkers
PASS (`tests/gg_serve_surface_check.py`, `tests/gg_ni_cpu_check.py`).

Operator debt (recorded, not tree defects): cells `1024in_512out obs=3` and
`2048in_1024out obs=1` were invalidated by a publishing-PC boot collision —
a bare serve attempt resolved `INFINITORCH_SHIM_ROOT` to the pre-GG tree
default (`projects/infini-torch-shim`) whose loader read 30B shards onto
cards 1–3 mid-cell. Re-run scheduled immediately post-ladder; the mitigation
is now documented (Recipe A/B/C export `INFINITORCH_SHIM_ROOT=$PWD`; future
cross-campaign boots must check `pgrep -f gg_ladder` and queue).

## What this tree carries (vs the v2026.12.14 tag)

- **The cleaning convention** (this freeze's reason): `.gitignore` tiers
  (default-deny on raw campaign output), `results/ledger.jsonl` promoted to
  the tracked verdict-of-record (11 backfill lines: iters 1–8 + lock-repro +
  GG-era observe + baseline pin — provenance "transcribed 2026-12-14";
  GG-M3 ladder rows ride `artifacts/gg/ladder_20261214/rows.jsonl` until the
  GG-M4 distillation), `results/runs/` verdict split, `generated/<launch_id>/`
  runconf (triton rules), driver two-write split in
  `tests/shim_tp4_observe.sh` (runconf at boot; summary → results/runs +
  ledger auto-append at emit).
- **GG-M2 generic captured serving, LANDED and ladder-measured** (no longer
  carried WIP): `shim_engine.py` (md5 `2060fe0d…`) — GENERIC selector +
  startup-once 36-graph policy (G-A rope bitwise assert / G-B capture / G-C
  parity probe gates), env-gated default OFF (`TP_GENERIC=0` = the parent
  tag behavior; rollback intact via `shim_engine.py.bak-ggm2/ggm3`).
- **Serve-surface decline gate** (new): `vendored_vllm/vllm_compat_il.py`
  (md5 `47df5e16…`) `serve_surface_decline` + both shim_engine boot sites —
  an unimplemented model (Qwen3-MoE 30B) fails BEFORE weight loading/
  allocation with the kernel/feature list (`moe.experts/grouped_gemm 18432`,
  `moe.router/softmax_topk_route 48`) + NI ledger rows; live capture at
  0 MiB card footprint. Backups: `vllm_compat_il.py.bak-ggserve`
  (`29d0bcb1…`).
- **Refined docs**: `notes/QUICKSTART-shimming-generic-20261214.md`
  (editorial pass: TL;DR-first, Recipes A/B/C with attached outputs,
  troubleshooting table), `notes/RECIPE-C-FULL-EXAMPLE-20261214.md`,
  `notes/vendored-vllm-qwen3-v3-vs-package.diff` (the vendoring delta,
  pristine original verified byte-identical to vllm v0.30.0),
  `notes/QUICKSTART-infinitorch.md` (+sixth-surface pointer).
- **New tools**: `tests/gg_ladder_observe.sh` / `tests/gg_ladder_20261214.sh`
  (the ladder instrument), `tests/gg_serve_surface_check.py`,
  `tests/gg_ni_cpu_check.py`, `tests/gg_moe_serve_exception.py`,
  `tests/gg_prep_ctx_20261214.py` (+ the built
  `evaldata/gsm8k200-ctx512|-ctx1k` sets), `tests/gg_moe_validate.sh`.
- **Plans**: `profile/PLAN-generic-decode-graph-20261214.md` (§8 GG-M1),
  `profile/PLAN-GG-M2-M4-generic-serving-20261214.md`,
  `profile/PLAN-GG-serve-surface-decline-20261214.md`,
  `profile/PLAN-batched-serving-shimming-20261214.md` (new milestone),
  `profile/GG-M2-RESULT-20261214.md`.
- **Carried drift declared** (parent-plan §2): `tests/ff_capture_proto.py`
  (FF_GENERIC + FF-M4c fixes), `profile/autohelix_request.json`
  (diagnostic), `notes/QUICKSTART-infinitorch.md` (+3 lines).

## Reproduction

GENERIC arm ladder (the freezing evidence): `GEN_CELL_* env bash
tests/gg_ladder_observe.sh` per cell, or the full loop
`bash tests/gg_ladder_20261214.sh`; rows + p50/p90/sanity/purity counters in
`artifacts/gg/ladder_20261214/rows.jsonl`; ladder log
`logs/gg_ladder/ladder_run.out` (evidence tarball). Serve-gate validation:
`bash /tmp/gg_moe_validate.sh` pattern (the Recipe C command + watchdog) or
CPU-only `tests/gg_serve_surface_check.py`. Code md5s of record:
`shim_engine.py` `2060fe0d…`, `vendored_vllm/vllm_compat_il.py` `47df5e16…`.

## Collision record

The first smoke attempt (launch id 20261214104820, other session) was
invalidated by this same ladder launching seconds later (fail-closed — no
verdict, no ledger line). Recurrence of the CAP_MAX=640 collision class from
the parent LOCK. The 10:48-class mitigation now stands: cross-campaign boots
check `pgrep -f gg_ladder` and queue; and every Recipe A/B/C export pins
`INFINITORCH_SHIM_ROOT=$PWD` so a bare boot can never resolve the wrong
tree.

## Prune / tracking policy (the convention, on the record)

- Default-deny gitignore: generated/, logs/, artifacts/, *.bak-*, tmp_deploy/,
  __pycache__, workdir, tracer_out_*, snapshots/*.tar.gz, *.latency.json (raw
  pre-tier form). Verdicts are never ignored: results/ledger.jsonl +
  results/runs/*.summary.json + docs.
- manifest.md5 (full evidence set) + manifest.git.md5 (tracked subset) both
  in the tag stage; sha256 of the evidence tarball is the content address.
- Old raw files were NOT deleted: they remain in the parent tag's evidence
  tarball (sha256 4c94d602…) and are ignored forward. Physical archiving of
  the worktree's pre-tier raw dirs is a separate, later, explicit step.

## Tarball + manifest (content-addressing of record)

- Evidence tarball: cptp4-tagstage/<TAG>/<TAG>/<TAG>.tar.gz — sha256 recorded
  in <TAG>.sha256 (assembled 2026-12-14); <TAG>.manifest.md5 (full set).
- Tracked set: <TAG>.tracked.tar.gz + <TAG>.manifest.git.md5 — exactly what
  the git tag tree carries.

## Known caveats carried

- Speed + self-consistency gates only; the eval/quality pass on correct-KV
  tokens (recommended in the parent LOCK) is still open — scheduled as the
  post-ladder evalscope A/B (GG-M3 tail), before promotion.
- GG-M3 ladder was IN FLIGHT at freeze assembly (33+/38; 2 collision-damaged
  cells + 2 eager controls outstanding): final ladder verdicts, the 2 cell
  re-runs, and the ledger distillation belong to GG-M4, not this tag.
- B=1 serving only; batched serving (concurrency > 1) is a NEW milestone —
  `profile/PLAN-batched-serving-shimming-20261214.md` (statics batching,
  padding correctness, `--max-batch-size > 1`).
- Long-output coverage is now structural (generic W=4096 window covers the
  ladder); the parent CAP_MAX caveat is superseded for the GENERIC arm.

## Publish runbook (executed on the operator PC; pod has no git)

1. git: plumbing commit on top of 5ecd3d6 (freeze commit) — new tree = parent
   tree + tags/<TAG>/ = the tracked set (manifest.git.md5-verified).
2. Annotated tag v2026.12.14-shim-v3-m15b-clean-freeze (renameable before
   push per house rule; ship/retag decisions remain human).
3. push: refs/heads/adapt/qwen3-235b-mars + refs/tags/<TAG>.
4. Release asset: <TAG>.tar.gz (evidence). gh CLI unavailable on the
   publishing PC — asset upload via API token or operator follow-up; the
   sha256 above is the binding content address either way.
5. Rollback base: the v2026.12.14 tag + its Lustre manifest.

## ADDENDUM (2026-12-14 13:2x +08) — trace prune enforced by GitHub pre-receive

The first push attempt was REJECTED by GitHub's pre-receive hook: the staged
set carried `leg-campaign/cp-tp4/profile/traces/X2-20261210133025/raw/
tp4-624292.json` at **419.44 MB** (GitHub limit 100 MB) — the m12 prune rule
("leg-campaign/*/profile/traces/ excluded") was missing from the freeze
stager and is now enforced, plus a hard 90 MB per-file stage guard. The trace
remains in the EVIDENCE tarball (content-addressed by sha256 above) — pruned
from git only. Tracked set re-staged: 587 regular files + 5 pointer files,
manifest.git.md5 re-verified.


## ADDENDUM 2 (2026-12-14 13:xx +08) — cleaned republish per CLEANING-RULES

Operator-directed prune per CLEANING-RULES-freeze-convention-20261214.md
(distill-then-prune + citation closure): root working papers (README-M*,
CAMPAIGN-*, L3/L4/F3 chases, TAKEOVER, TRACE-DIFF, TP4-RESULT, executed
PLAN-levers), historical notes/ results (quickstarts/spec/arch/diff kept),
and leg-campaign/ history pruned from the TAG TREE — citation closure
rescued 44 cited files. Capability + verdict layers intact
(code/tests/drivers/results/ledger/profile current-campaign docs).
The tag was force-moved from 5375c0b564df956ad64a6f43ed76a272d0940003 to this commit per operator
directive ("do clean and republish"); the prior commit remains reachable
in history; nothing was destroyed remotely (evidence tarball sha256
7d515a4f… on Lustre + parent tag unchanged).
