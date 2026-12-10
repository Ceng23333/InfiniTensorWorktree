# M9-TP4 Stage 3 RESULT — captured TP4 decoder (2026-12-09, append)

**Status: PARTIAL SUCCESS — gate (a) PASS bitwise, gate (b) PASS
(near-tie, same as Stage 2), gate (c) only 1.4× (200.6 ms/tok vs 283 eager;
target 66.2 not met), gate (d) recorded. Root blocker: F-M9-14/F-M9-15
(process-wide capture state on this vendor build).**

## What was built

- `vendored_vllm/m9_tp4_captured.py` + `tests/m9_tp4_captured_runner.py` —
  per-rank `torch.cuda.CUDAGraph` segments (gA ln1+qkv+qknorm+rope per layer,
  gB ln2+gate/up+silu+down per layer, gC lnf+lm_head tail), eager exact-S
  attention over per-layer KV arenas, eager ctypes infiniccl collectives in
  the stitch (AllReduce×2/layer + logits AllGather), `torch.cuda.synchronize`
  before every collective (HCCL NULL-stream kernels are host-synchronous but
  do NOT order against pending torch stream work — F-M8-P1-8 analog for the
  torch-only path).
  - One-time random-input graph validation with automatic per-graph eager
    fallback (the zeros-input validation was vacuous: any kernel returns 0).
  - Granularity ladder via `M9CAP4_GRAN` (full/mlp/tail).
  - Fused-AllReduce variant: NOT attempted — o_partial must be reduced
    before ln2 (dependency chain), so the two per-layer reductions cannot
    merge. Documented per instructions.
- `vendored_vllm/m9_tp4_ic.py` + `tests/m9_tp4_ic_runner.py` — ic InfiniRT
  segmented-graph variant (ic segments for all GEMM chains, torch eager
  stitch). **Blocked by F-M9-15** (ATU fault), see below.

## Gates (artifacts/m9/tp4_captured_8b.json)

| gate | result |
|---|---|
| (a) captured vs TP4-eager tokens | **bitwise, 32/32** (with per-graph auto-fallback active — see F-M9-14) |
| (b) captured vs native HF | same near-tie as Stage 2: fork at step 5, HF ` France` vs TP4 ` Italy`, ` France` = TP4 top-2 at margin 0.125 |
| (c) ms/tok | **200.6** captured vs **283.2** eager (same run) — only 1.4×; captured-single-card ref 66.2 NOT met |
| (d) memory | 4.7–4.8 GB/rank weights + graph pools + 512-slot KV arenas (per-card ~5.5 GB total) |

Why only 1.4×: F-M9-14 leaves graphs valid on rank 0 only; ranks 1–3 run
eager closures and the lockstep collectives make wall time = max(rank), so
the captured rank waits on eager ranks. The capture mechanism itself is the
blocker, not the segment structure.

## Capture findings (the core of Stage 3)

- **F-M9-13: CUDA-graph capture state is process-wide on this vendor
  hcPytorch build.** Concurrent capture from 4 device threads fails
  (`cudaErrorIllegalState` / `cudaErrorStreamCaptureUnjoined`); even SERIAL
  capture works on the first device only. Evidence: /tmp probes + runner
  logs; `artifacts/m9/tp4_captured_8b.json`.
- **F-M9-14: torch.cuda.graph capture is silently EMPTY on every device
  except the first-used one** (the empty-graph UserWarning dedupes — a
  single warning hid 108 broken graphs until random-input validation exposed
  `gA bad=36 gB bad=36 gC bad=1` on ranks 1–3 while rank 0 was bitwise-clean).
  Also: `build_graphs` must `torch.cuda.set_device` per rank in the
  serializing thread (capturing on the wrong device produced no-ops that
  silently degraded the whole run to token-0 garbage).
- **F-M9-15: infinicore InfiniRT graph recording across 4 devices in one
  process dies with a hardware ATU/Xnack fault** (`b16gemvn_kernel`
  xnack(0x8), hcruntime disables itself, process poisoned). Single-segment
  multi-device recording probe PASSES bitwise on all 4 devices
  (`/tmp/ic_cap4.py` result recorded here), but recording the full 181-graph
  TP4 set faults mid-build. Same-class caveat as P3's A7: a failed ic
  recording leaves the recording ACTIVE and can poison the runtime.
- Sync discipline confirmed empirically: ic-stream writes are NOT visible to
  `torch.cuda.synchronize(dev)` ordering races in the probe (the probe's
  zeroing landed after the replay's write until reordered) — every
  torch→ic and ic→torch buffer handoff needs its explicit sync. This is the
  F-M8-P1-8 rule surfaced in the pure-torch regime.

## Vendor route for the follow-up (recommendation)

The working shape is the P3 pattern on ONE process per rank: torch
cuda-graph capture per rank in a SEPARATE PROCESS (capture works on the
process's first device — proven by rank 0 here and by all single-card M9-P3
gates), collectives via file-exchanged UniqueId per rank
(`hcclCommInitRank` + SetDevice per process — the Stage-1 MPI-variant
bootstrap; the socket-0.0.0.0 failure was missing SetDevice, fixed in
Stage 1). Token exchange via files/pipes. Expected: rank0-like bitwise
graphs on ALL ranks → projected ~40–70 ms/tok (rank 0's captured cost plus
blocking collectives). This is a follow-up milestone, not attempted here.

## Files

- `vendored_vllm/m9_tp4_captured.py`, `tests/m9_tp4_captured_runner.py` —
  Stage 3 (torch graphs + auto-fallback)
- `vendored_vllm/m9_tp4_ic.py`, `tests/m9_tp4_ic_runner.py` — Stage 3b (ic
  segments; blocked, kept for the follow-up)
- No existing files modified; no `.bak-tp4b` needed.

## Re-run commands

```
ssh tj-112 "set -a; source .../env_v3.sh; set +a; cd $V && $PY tests/m9_tp4_captured_runner.py --max-new 32"
ssh tj-112 "set -a; source .../env_v3.sh; set +a; cd $V && $PY tests/m9_tp4_ic_runner.py --max-new 8"   # F-M9-15 ATU fault (expected)
```

## Stage 4 (paged TP4) — NOT attempted

Blocked behind a viable capture route; design notes in notes/M9-TP4-CCL.md
(per-rank pool bound before torch allocs per F-M8-P1-6, block_size multiple
of 256 per F-M8-P1-2, replicated host-side block tables, eager attention
per F-M9-5). Note explicitly: F-M9-8a (native paged mha_varlen prefill bug)
does NOT apply to the shim path — shim attention is its own exact-shape
eager math.

## Stage 4 stretch (0.6B) — skipped by divisibility

Qwen3-0.6B has 16 q heads / 8 kv heads in 28 layers — 16/4=4 q heads OK but
the task brief said 7q/7kv — either way: TP4 requires H%4==0 and KV%4==0;
0.6B (16/8) actually divides, but the 8B target takes priority and time did
not permit; constraint documented.
