# MILESTONE M12 — not-implemented throw discipline while shimming; gated by a
# Qwen3-MoE 30B shim attempt with a complete NI kernel/feature summary

Date: 2026-12-11 · Status: **GATE PASSED · COMPLETE** (kick-off 11:17, gate done 12:02 +08)
Parent: M11.1 (fair matrix, GATE-PASSED) · Host: tj-112 · Surface: `shim-v3/infinitorch/`

## Objective

Make every "not implemented" reached while shimming throw a **structured, loud**
exception — never a silent torch fallback, never an opaque vendor error — and gate
the mechanism by **attempting to shim Qwen3-MoE 30B via infinitorch**: the attempt
must produce the COMPLETE list of not-implemented kernels/features (summary for
further development), with a completeness proof, not a first-error crash.

## Work items

| # | item | surface | state |
|---|---|---|---|
| 1 | NI core: `ShimNotImplemented` (structured: surface/op/kind/cls/reason/hint/hf_file_sha) + JSONL ledger + strict/collect modes (no silent mode) | `infinitorch/ni.py` (new) | ✅ DONE |
| 2 | MoE plan template mirroring `modeling_qwen3_moe.py` (transformers 5.20.2): dense parts reuse the implemented surface; MoE sites (router/dispatch/experts/combine) each raise their own NI site, site-ordered so one collect run enumerates ALL of them | `infinitorch/hf/models/qwen3_moe.py` (new) | ✅ DONE |
| 3 | THE GATE — shim attempt on Qwen3-MoE 30B: bind → meta key parity (18,867↔18,867) → collect-mode stage walk (241 throws, 5 unique sites, 48/48 sparse layers) → AST op closure (13/13 pairs, 0 unaccounted) → dense strict-mode regression guard | `tests/m12_moe_ni_gate.py` + `tests/run_m12_moe_ni_gate_20261211.sh` → `artifacts/m12/m12_moe_ni_gate_20261211/` | ✅ **DONE — GATE PASSED** (12:01:29–12:02:04, rc 0) |
| 4 | NI summary note (the deliverable list + dev pointers + loader finding) | `M12-NI-SUMMARY-20261211.md` + `leg-campaign/m12/` | ✅ DONE |

## Result

**5 not-implemented sites** (complete, closure-verified; full detail in
`M12-NI-SUMMARY-20261211.md`): `moe.router/softmax_topk_route` (feature),
`moe.dispatch/token_expert_scatter_gather` (feature), `moe.dispatch/weighted_combine`
(feature), `moe.experts/grouped_gemm_gate_up` (kernel), `moe.experts/grouped_gemm_down`
(kernel). Accompanying loader finding: per-expert 2-D checkpoint keys vs fused 3-D
file parameters — reconciled at meta level (18,867 = 18,867), fused-stack loader
still to build. Build order proposed: router → dispatch/combine (bridge math) →
grouped GEMMs (E-loop first, vendored kernel for perf).

## Non-goals

- No MoE kernel implemented in M12; no accuracy/latency claims.
- Frozen harness tree untouched; no measured phases (gate ran card-free, after the
  M11.1 reproduction finished).

## References

`M12-NI-SUMMARY-20261211.md` (this directory) · dense template
`infinitorch/hf/models/qwen3.py` · gate artifacts `artifacts/m12/m12_moe_ni_gate_20261211/`.
