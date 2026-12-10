# MILESTONE M7 — single-card perf profile: chase InfiniLM native (rank-1 goal, added 2026-12-08)

Status: active (planned+profiling started 2026-12-08)
Predecessors: M4/M6 frozen; Gate D′ PASS (2.65× @32B-56L, 37.5 ms/tok @0.6B).

## Scope
Instrument and rank the single-card captured-decode cost structure against
the native InfiniLM reference, then propose (and quick-win where trivial) the
dispatch-gap closure. Scales: Qwen3-0.6B (28L, full) and Qwen3-32B (56L).

## Deliverables
1. **Per-stage profile matrix** (`artifacts/m7_profile_{06b,32b}.json`):
   per-layer breakdown — proj segment / rope+append (eager stitch) / attn
   segment / o+residual segment / mlp segment / final norm+lm_head tail —
   plus ic-replay vs eager-stitch fraction and host-dispatch estimate.
2. **Gap table vs InfiniLM native**: 0.6B (24.2 ms/tok measured) and 32B
   (frozen TP4 82±2 band as reference; TP1 does not fit — recorded).
3. **Hotspot ranking** with per-hotspot closure proposal (segment granularity,
   stitch batching, tail capture, etc.) in `README-M7.md`.

## Gates
- **G-M7-1**: profile matrix complete at both scales, totals reconcile with
  end-to-end ms/tok (±10%).
- **G-M7-2**: hotspot ranking emitted with ms/tok attribution per item and a
  closure plan per top-5 item.
- **G-M7-3** (stretch): at least one quick-win dispatch reduction demonstrated
  measurably (≥5% ms/tok at 0.6B) without parity loss (verdict PASS retained).

Non-goals: paged-KV (deferred rank-2), multi-GPU (rank-3), vendor F-3.
