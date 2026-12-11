# M7 evidence log — single-card perf profile (2026-12-08, tj-112)

Profiler: `tests/m7_profile.py` · artifacts `artifacts/m7_profile_{06b,32b}.json` ·
logs `logs/postfix/m7_{06b,32b}.log` · milestone spec `notes/MILESTONE-M7-profile.md`.

## Profile matrix (steady-state ms/tok, half-step aggregation, infiniops)

| Stage | 0.6B (28L, full) | 32B (56L) |
|---|---|---|
| proj segment (ic replay) | 1.86 | 8.07 |
| attn segment (ic replay) | 0.84 | 1.70 |
| o+residual segment (ic replay) | 3.37 | 8.64 |
| mlp segment (ic replay) | 2.28 | 31.93 |
| **segment total (ic replay)** | **8.35 (21.7%)** | **50.33 (45.1%)** |
| **eager stitch (rope, append, mask, embed, tail, dispatch)** | **30.07 (78.3%)** | **61.14 (54.8%)** |
| **wall** | **38.42** | **111.47** |
| InfiniLM native reference | 24.2 (incl prefill, measured) | 82±2 (frozen TP4 band) |

## Gap analysis
- 0.6B: wall 38.4 vs InfiniLM ~24 → gap ≈ 14 ms/tok; eager stitch alone is
  30 ms — closing half of it beats native.
- 32B: wall 111.5 vs InfiniLM TP4 ~82 → gap ≈ 30 ms/tok; eager stitch is
  61 ms — closing a third of it matches native TP4.

## Hotspot ranking (G-M7-2)
1. **Per-replay host dispatch** — 4 replays/layer × 56 = 224 coordinator calls
   per token, each paying Python→ic dispatch + sync accounting. Closure: fuse
   proj+o+mlp into ONE ic segment per layer (3→1 replays; attn stays separate
   — rope/append are eager between them); eliminates ~112 dispatches/tok.
2. **Eager rope math** — per-layer fp32 rms-norm + rotate over tiny tensors in
   torch, plus 2 ic-buffer writes. Closure: move q/k per-head norm + rotation
   into the proj segment via ic ops (reshape buffers to per-head 2-D rows,
   B5-rule compatible) — removes 56 × torch round-trips.
3. **Tail (final norm + lm_head)** — 2 eager ic calls + host overhead per
   token. Closure: capture as a 57th segment (fixed shapes).
4. **Append/mask/cos-stitch** — narrow-copy appends are already ic; the mask
   and cos/sin slice writes are tiny torch ops — lowest priority.
5. **mlp segment at 32B** (31.9 ms) — the only scale-dominated compute item:
   down_proj at 18k intermediate is bandwidth-bound; capture already amortizes
   launch, so this approaches the hardware floor (no action expected).

## Gates
- G-M7-1 profile matrix complete + totals reconcile (8.35+30.07=38.42 ✓;
  50.33+61.14=111.47 ✓): **PASS**
- G-M7-2 hotspot ranking with per-item closure plan: **PASS** (this document)
- G-M7-3 (stretch) quick-win ≥5% ms/tok: **OPEN** — item 1 (segment fusion)
  is the designated first candidate.
