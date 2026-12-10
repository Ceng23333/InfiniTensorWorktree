# RESULT — cp-tp4 promotion (frozen 2026-12-10, host tj-112)

Campaign **cp-tp4-profile-8b**: profile the CP TP=4 leg by AutoHelix
iterations. Full evidence: `shim-v3/leg-campaign/cp-tp4/` (STATUS.md,
ledger.jsonl, iters/iter-1.md, iters/iter-2.md, profile/, probes/, observes/,
constraints/).

## Headline
`cp_tp4_decode_ms_tok` (CapturedTP4 harness: thread per rank on cards 4-7,
prompt "The capital of France is", 32 greedy tokens; p50 of the 31 per-step
decode walls, rank 0):

| stage | ms/tok | vs baseline |
|---|---|---|
| baseline pin (tag m9-cpresume tree) | 154.6394 | — |
| iter 1 L-capstream | 65.6867 | −57.5% |
| iter 2 L-capattn | **22.3600** | **−85.5%** |
| re-run observe (independent process) | 22.5244 | −85.4% |

Goal <= 33.79 (BP-TP4 parity) **MET** at iter-2 -> `surpass_stop`; loop
stopped (R1/R7). Budget: 2 of 6 iterations.

**Metric caveat:** this is the harness per-step decode wall at 32 tokens,
NOT a served-latency benchmark. The number is not comparable to evalscope
CP-leg walls (37.17 -> 22.15 in cp-resume) without saying so.

## Frozen artifact
`vendored_vllm/m9_tp4_captured.py` md5 `425aded77e6087fb03a168381390bd6b`
(ancestor `3f9d1547` = iter-1; pre-campaign `5c4a6692` in
v2026.12.10-shim-v3-m9-cpresume). `m9_tp4_model.py` unchanged
(`fa24c68722b69ff3a49a72bee7fe701a`).

## Mechanisms (two levers, both source, both bitwise-preserving)
1. **F-TP4-3 / L-capstream** — torch.cuda.graph without an explicit stream
   uses ONE class-level default capture stream bound to the first capturing
   device (rank 0's card). Ranks 1-3 captured EMPTY graphs (torch
   UserWarning "The CUDA Graph is empty ... wrong device or stream"; 73/73
   random-input validation failures) and fell back to whole-rank eager:
   ~126 ms/step of on-CPU dispatch per rank, pacing every rank through the
   device-wide pre-AllReduce sync (F-TP4-1). Fix: per-rank
   `torch.cuda.Stream(device)` passed to `torch.cuda.graph(stream=...)`.
2. **F-TP4-5 / L-capattn** — with all ranks capturing, the eager exact-S
   attention dispatch dominated: 52.8-53.2 ms/step host on every rank
   (36 layers x ~19 dispatches under 4-thread GIL) vs 16.7 ms device. Fix:
   capture the `_attn_eager` body verbatim as one CUDA graph per
   (layer, s); identical kernels and buffer addresses => bitwise by
   construction; per-graph random-input validation keeps the eager fallback.

Parity held at every gate: in-run captured == TP4-eager bitwise, votes match
across ranks, and the independent 64-token workload's stream is IDENTICAL to
the pre-lever reference (HF-divergence class unchanged, 17).

## Attribution method
hcTracer is incompatible with this 4-thread process (F-TP4-2: `-t api,stream`
kills the threaded weight load; `-t api` SIGSEGVs at the first concurrent
eager step). Attribution used in-process instrumentation instead: per-phase
timers, per-thread schedstat CPU accounting, and an uncontended CUDA-event
device-time micro-benchmark (`probes/D1_dev.json`, `probes/D2_postcap.json`).

## Known issues carried (read before promoting further)
- **F-TP4-6** — L-capattn's lazy build lands in decode step 1: a one-time
  **24.68 s** warm-up (2556 captures x 4 ranks, serialized by a class lock;
  step mean 818 ms vs steady-state min 21.55). Invisible to the p50 metric,
  real for time-to-first-token. It also builds s 0..70 where only s0.. is
  ever replayed. Follow-up: pre-build at startup / build from the seed
  watermark.
- **F-TP4-4** — run-level regime shifts in the baseline regime (fast ~149 /
  mid ~160 / slow ~176 ms); NUMA pinning made it worse or neutral and was
  NOT adopted. Handled by the 10% baseline tolerance.
- **Tooling** — runner field `timing_ms_per_step` is mislabeled (values are
  seconds/step). No post-iter-2 re-attribution was run (loop stopped at
  goal); rank vertex says so.
- **Rejected pre-gate** — L-attnvec (strided-view bmm to skip
  repeat_interleave) is NOT tensor-bitwise vs the canonical path
  (`probes/opcheck_iter2.json`, P2-P4 false); never spent a gate on it.

## Tarball contents
`shim-v3/` snapshot, 947 files. **Excluded on purpose** (same class the
m9-cpresume tag applied): raw hcTracer captures under `tracer_out*` (~8.6 GB
on Lustre) and `profile/traces/*/raw/`, profiler sqlite timelines, `build/`,
`workdir/`, `__pycache__`. Also excluded: the nested snapshot tarballs of the
older tags (`snapshots/v2026.12.08-shim-v3-m7.tar.gz`,
`snapshots/v2026.12.09-shim-v3-m9.tar.gz` — already published as git tags;
their sha256 is recorded in LOCK). Nothing excluded is deleted at the source.
`m8/qwen3-0.6B-1L` is a model symlink on the host and is empty here. Verify
with `v2026.12.10-shim-v3-m10-cptp4.manifest.md5` (947 entries; regenerated
FROM the tarball bytes because in-place md5 on the Lustre client is
unreliable).

The `<tag>.tar.gz` itself (sha256 `1898a5a4…e95a9`, 12 MB) is **not in git**:
it is a byte-for-byte gzipped copy of the extracted tree beside it, so it adds
nothing the commit lacks, and the publishing link resets on uploads above
~64 KB. It remains on Lustre at
`worktrees-xstream-20261207/cptp4-tagstage/<tag>/<tag>.tar.gz` (+ `.sha256`)
for on-cluster verification by tarball extraction.
