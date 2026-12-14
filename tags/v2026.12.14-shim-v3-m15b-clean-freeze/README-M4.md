# M4 evidence log — graph coordinator, graph-management decoupling (2026-12-07 night, tj-112)

Design: PROPOSAL-aten-with-graph (S² dual capture, single-stream stitch) +
PROPOSAL-graph-management-layer vocabulary, implemented for the v3 facade.

## What M4 delivers
- `services.graph.GraphCoordinator` — registry + lifecycle over named segments:
  IDLE → WARMUP → CAPTURE → READY → INVALID (re-capture recovers); **cancel-on-error
  in every ic capture path** (carried A7 caveat: a failed capture leaves the recording
  ACTIVE and poisons the runtime); `IcSegment` (InfiniRT segmented-graph recording) and
  `TorchSegment` (torch.cuda.graph on hcPytorch) wrappers.
- `memory.ActivationArena` — named ic-owned static buffers, registered per region with
  provenance: the fixed-address substrate capture requires (no allocation inside
  capture windows — the ATU rule).
- **Shim-level auto-retain** (W3-production pattern): during graph recording, every
  foreign operand/result of a shim op (`matmul`/`add`/`mul`/`rms_norm`/`embedding`/
  `silu_and_mul`) is `retain_external`-ed automatically (stats: `retain_stats()`).
  ic graphs REJECT foreign memory unless retained — this makes the whole facade
  capture-eligible without per-caller bookkeeping.

## Premise probes (all on this build, bf16, infiniops backend)
| Premise | Verdict | Numbers |
|---|---|---|
| ic graph replay tracks input mutations | **WORKS** | InfiniRT segmented graph runtime; max\|d\| **0.0** (bitwise) after buffer mutation; replay **54.6 µs/run** (2-op segment) |
| torch.cuda.graph on hcPytorch | **WORKS** | replay tracks input mutations twice, max\|d\| **0.0**; 47.3 µs/run (attention-shaped segment) — operands must be pre-transposed CONTIGUOUS (a transposed view inside the capture window mis-shapes: F-M4-2) |
| ic graphs accept foreign operands | **ONLY WHEN RETAINED** | without `retain_external`: `graph capture requires tensors backed by InfiniCore-owned memory`; with the shim auto-retain: foreign operands capture cleanly |

## G-M4 verdicts — ALL GREEN (real 32B shapes, bf16)
| Gate | Verdict | Evidence |
|---|---|---|
| G-M4-1 capture oracle (MLP-tail ic segment at real shapes + torch attention-style segment) | **PASS** | `artifacts/g_m4_capture_oracle.json` — replay tracks input mutations: ic rel **6.97e-3** / torch **0.0**; ic replay 576.9 µs per 6-op MLP-tail segment (**~96 µs/op vs ~420 µs eager per call — capture wins ~4× per op**); alloc-free over 100 replays; cancel-on-error clean + runtime unpoisoned |
| G-M4-2 coordinator lifecycle | **PASS** | `artifacts/g_m4_lifecycle.json` — full state machine; replay-on-INVALID raises; re-capture recovers; capture-error surfaces with recording canceled; runtime unpoisoned; registry bookkeeping + invalidate-all + selective re-capture |
| Regression | **PASS** | selftest 13/13 · gate-B fp32 PASS · M3 arena PASS · M3 alloc-free PASS |

## Findings
- **F-M4-1: ic graphs require InfiniCore-owned (or retained-foreign) operands** — the
  shim now auto-retains foreign operands during recording; raw `C.*_` callers must
  retain manually.
- **F-M4-2: torch.cuda.graph capture mis-handles transposed-view operands** on
  hcPytorch (shape error inside the capture window) — pre-transpose to contiguous.
- **F-M4-3 (perf shape)**: ic replay ≈ 96 µs/op vs eager ~420 µs/op on the big GEMMs —
  capture wins ~4× per op; replay latency is kernel-bandwidth-dominated (the MLP-tail
  segment moves ~1 GB of weights per replay). Full-step replay is projected well under
  the 222 ms/tok target; the M4-continued integration converts the projection into a
  measurement.

## M4-continued scope (documented, next work item)
Full static-shape decode engine wired into `qwen3.generate(capture=True)`: padded-KV
static shapes + per-step mask/position buffers (device-content updates — replay tracks
buffer mutations, proven) + ic segments per layer + torch attention segment per layer +
S² stitch; then the replay-decode measurement vs eager 333 ms/tok. F-6 (native hybrid
band diagnosis) and F-3 (teardown fix) remain gated to M4-6.

## Rollback
Base for M4-continued = M3 freeze + this supplement
(`snapshots/shim-v3-m3.manifest.md5.m4`). Vendor hardlink fork untouched.
