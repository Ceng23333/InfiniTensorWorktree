# LOCK v2026.12.14-shim-v3-m15b-ff-m4-aringraph (2026-12-14)

shim-v3 tree frozen after the M15b facade-fusion REARM: the CAPTURED TP4
decode serving (AR-in-graph piecewise runner) crossed the campaign stop rule —
**14.90 ms/tok median** (3 tool-routed observes 14.8658/15.0402/14.9043, ±0.5%)
= **0.80× the native paged reference** (18.7039, baseline reproduced same day,
1.32% drift) and 0.091× the eager iter-6 band (163.81). Goal ≤ 20.85
SURPASSED; ledger iter-7 (accept, 30.49) + iter-8 (surpass_stop, 14.90).
Frozen by direct operator request ("lock and push the infinitensorworktree as
remote tag", 2026-12-14); landing on main is NOT implied by this tag.

Parent tag: v2026.12.11-shim-v3-m14-cpbackend. Base commit of the ITW repo
(InfiniTensorWorktree-qwen3-235b) at freeze: edf074eb0a097b0759cb1a787462efccd520f1fe
on branch adapt/qwen3-235b-mars (UNCHANGED since the m12 freeze — the FF track
is harness-side: shim-v3 only, zero model-file edits, native family frozen).

## What this tree carries (vs the m14 tag)

- **FF-M1b**: `tests/ff_capture_proto.py` — the piecewise captured-runner
  prototype with the aligned per-layer sum instrument, position-matched
  G2-span gate, 6-stage per-op capture bisect, multi-position gate (p=8/96/128
  bitwise), boundary sweeps (256/512/768 crossings), AR-in-graph mode
  (FF_AR_IN_GRAPH). Two proto feed-wiring root causes fixed on the record
  (layer-0 input static; segB accumulated-residual chain).
- **FF-M2c/M3 serving**: `shim_engine.py` — per-position captured decode
  (lazy capture at first hit + 16-position sweep chunks on per-chunk graph
  pools), ctx table_t retention, per-step branch logs, faulthandler forensics,
  P3-on-captured hook (`INFINITORCH_M15_TP_PROF_REPLAY=<N>`), CAP_MAX /
  TP_LAZY / TP_SWEEP knobs, chunk-pooled lazy captures (the (512,128) io-point
  OOM fix). `vendored_vllm/vllm_compat_il.py` — the pool-axis KV-scatter fix
  (shape[2]=KVH vs shape[1]=block size: the p=256 OOB abort that blocked BOTH
  arms — refutes the recorded shim-tier-cannot-be-captured conclusion),
  capture-mode attention stage logs (env-gated).
- **FF-M4 AR-in-graph**: ONE graph per layer (segA → ar_g → segB → ar_g) on a
  dedicated captured PG (`_AR_GPG`); zero eager ARs, zero per-layer syncs.
  Design law 4 REVISED (probes v2/v4 in `probes/`: side-stream capture
  discipline + dedicated PG — hccl ARs execute correctly at replay; the
  08:45 probe was a stream-discipline artifact).
- **Driver**: `tests/shim_tp4_observe.sh` — debug env opt-in
  (INFINITORCH_M15_CUDA_LB / INFINITORCH_M15_DBG), probe parameterization
  (INFINITORCH_M15_PROBE_DATASET/_MAXTOK/_LIMIT/_WARMUP) for the io-length
  ladder, PYTORCH_ALLOC_CONF=expandable_segments.
- **Campaign records**: `profile/` — MILESTONES/FINDINGS/STATUS (2026-12-14
  resolution + law revision), lever diffs `profile/levers/L-tp4/`,
  attribution. (The autohelix ledger/baseline live in the operator profile on
  the harness side, NOT in this tree.)

## Reproduction (2026-12-14, host tj-112, cards 0–3)

Standard wall point (gsm8k200 prompts, 10 requests × 128 tok, driver
`tests/shim_tp4_observe.sh` with INFINITORCH_M15_TP_CAPTURE=1
TP_CAP_MAX=128 TP_LAZY=1): tool-routed observes on the frozen code
**14.8658 / 15.0402 / 14.9043** (median 14.90, ±0.5%) + the post-clean
lock reproduction **14.6677** (autohelix_observe, baseline traced,
surpass_stop). IO-length ladder de-risk: block crossings 256/512/768 clean
(27 positions × 4 ranks, proto); (514-in,128-out) = **14.6195** sanity-green;
(514-in,512-out) mechanically green (0 err, 1536/1536 tok, 126.52 ms/tok =
the CAP_MAX=128 captured head + eager tail — coverage knob, not a defect).

## Tarball + manifest (content-addressing of record)

Tarball: sha256
4c94d602bf45561e550050abd0996e5e84487bcec7b76dc3e3655b28823534db
(16 MB, 1505 files + 5 symlinks) — a gzipped copy of the shim-v3/ tree in
this directory. `<tag>.manifest.md5` (1505 entries) verifies the snapshot
tree file-by-file (md5sum -c: 1505/1505 OK, 0 failed, verified 2026-12-14).
PRUNE RULE (the m12 standard, applied): workdir/, tracer_out_*,
leg-campaign/*/profile/traces/, __pycache__/*.pyc, tmp_ff/ (lever scratch),
and the stray `--help` redirect junk file are excluded — diagnostics and
caches, never verdicts. The m8 model symlinks ride along as symlinks
(m12 convention; they die on checkout).

Result evidence in this directory: `RESULT.md` (indexes the campaign docs in
the snapshot) + `probes/` (ar_cap_probe2/3/4.py — the AR-in-capture proofs).

## Known caveats carried

- The wall gates measure SPEED + self-consistency (votes/parity/sanity). The
  KV-scatter fix means tokens are computed on CORRECT kv only since this tag —
  a generation-quality/eval pass is RECOMMENDED before promotion.
- Long-output coverage is the CAP_MAX knob: beyond the budget the decode tail
  runs eager (the (514,512) point = 126.52 mixed). The next planned work
  (generic decode graph policy) removes the budget class entirely.
- CAP_MAX=640 full-coverage at (514,512) is UNTESTED (the probe run collided
  with a concurrent driver launch — invalid, not failed).

## Publish runbook (assembled on the publishing PC, per the m12 discipline)

1. On the publishing PC, on top of origin/adapt/qwen3-235b-mars, apply the
   shim-v3 delta vs the m14 tag (the campaign files listed above; this
   directory is the authoritative tree — tarball is the content address).
2. Commit the freeze ("shim-v3: FF track — captured TP4 decode serving,
   AR-in-graph; goal ≤20.85 surpassed at 14.90 ms/tok (iter-8)"), then the
   docs commit (profile/ records).
3. Tag: `git tag -a v2026.12.14-shim-v3-m15b-ff-m4-aringraph -m "LOCK: captured
   TP4 decode serving; 14.90 ms/tok = 0.80x native; iter-8 surpass_stop"` and
   `git push origin adapt/qwen3-235b-mars --tags`.
4. Rollback base: the m14 tag stage, or this manifest.
