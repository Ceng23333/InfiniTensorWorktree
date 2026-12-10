# iter 2 — L-appbatch — ACCEPT (noise-level tie; hypothesis falsified)

- **Lever**: L-appbatch — append write shape
  (`vendored_vllm/m9_captured_paged.py`, diff `242f1751` → `8ba7812a`, +18/−7
  over the L-roll base)
- **Mechanism**: pre-sliced contiguous `copy_` targets instead of the ic-bridge
  advanced-indexing setitem for the per-layer pool appends; roll extend sourced
  from `k_rope_t`/`v2_t` directly (no pool read-back; concurrent writes).
- **Constraints**: gm82 8B stream parity **PASS** (bitwise vs native HF) +
  tree sanity **PASS**, both with the lever loaded.
- **Metrics** (autohelix_observe vs pinned baseline `4bb60e17`; pre-lever
  reference reused from iter-1 post-observe — tree unchanged between iters):
  - before: **38.6788** ms/tok
  - after: **38.6842** ms/tok (+0.005, +0.014% — noise-level tie)
  - gate (max +2%): PASS → diff kept per contract
- **Lesson**: hypothesis falsified — the per-layer appends were already single
  bridge copies; the `d2d_copies` block (3.68 ms/step traced) is dominated by
  expand-materializations and attn_out writes pinned by the bitwise contract
  (F-M9-5 keeps the attention op sequence fixed).
- **Plateau evidence** (robust attribution, tracer-inflated, ranking-only):
  remaining python-reachable levers sum < 2 ms/tok unprofiled vs the 9.7 gap
  to goal. Dominant floors:
  1. GEMV kernel floor 10.9 ms/step (vendor; Ask-1 ticket, plan out-of-scope)
  2. per-replay sync tax 17.5 ms/step (150 syncs/step × 98 µs median; gap
     histogram: every sync within 0–4 graph launches → per-segment-replay
     synchronous runtime; syncprobe2: 0 syncs inside any segment `_run`;
     syncprobe3: count invariant across write-site variants → NOT the eager
     stitch; syncprobe1: only ~9.4/step python-visible) — vendor/runtime
     ticket material (batched/async segment replay)
  3. graph dispatch 5.7 ms/step (same granularity)
- **Loop decision**: STOP at iter 2 of 8 — confirmed plateau; goal 28.98
  unreachable without vendor changes. Ship decision stays human.
