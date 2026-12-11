
---

# M7 G-M7-3 (stretch) — stacked/batched-rope attempt: FAILED, ROLLED BACK (2026-12-08 16:30)

Attempted the rank-1/rank-2 closure quick win: vectorize the eager rope across
all layers (v1 stacked ic buffers + narrow views; v2 torch-side staging with
per-layer copies).

## Outcome
- **v1** (ic narrow views as captured-segment operands): silent NATIVE crash
  (no traceback; buffered stdout lost). Lesson: ic narrow views are not
  supported as ic-segment operands on this build.
- **v2** (torch-side staging, per-layer copies, one vectorized norm+rotate):
  runs and capture READY, but **silent numerical corruption** — h_norm blows
  up (2.457e+04 vs 112.6) while layer-0 attention output stays correct
  (2.968); a post-scatter `sync_stream()` did NOT fix it. Shapes were verified
  correct at each stage (dbg print); root cause is NOT shapes/broadcast —
  suspects: capture-time warmup pollution interacting with the new
  execution order (gather-loop proj replays for all layers precede all
  appends/attn), or per-segment ic graph replays reading staging-adjacent
  state. Needs probe-M-style per-stage numeric chase before retry.

## Tree state (restored + verified)
`infinitorch/hf/models/qwen3.py` rebuilt deterministically:
`.bak-fixnorm` → `patch_rope_order` → `patch_step_sync` (the known-good
G-M4-3 PASS state). **Gate re-run: verdict PASS, parity=True** after rebuild
(`logs/postfix/rollback_check4.log`, `artifacts/postfix/rollback_check4.json`).
All stacked/batched-rope remnants removed (grep `_qs` = 0). The debug print
from the failed attempt is gone (rebuilt from clean base).

## G-M7-3 status
NOT achieved. The fact-ranked closure items (stream-cache, stitch capture,
device-handle cache) remain valid targets; the rope-vectorization specifically
is blocked until the v2 corruption is root-caused (suspects listed above).
