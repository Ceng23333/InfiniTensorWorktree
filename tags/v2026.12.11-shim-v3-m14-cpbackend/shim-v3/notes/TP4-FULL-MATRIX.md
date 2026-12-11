# TP=4 FULL MATRIX — 3 legs × full I/O ladder (+ production-entry line)

> **Corrections (M11.1, 2026-12-11) — this document is kept as the pre-fair record.**
> - **Section A is an all-EAGER table.** Both BP and VL ran with graphs off (VL:
>   `enforce_eager: true`). With graphs enabled on both legs the picture inverts: VL-TP4 is
>   **5.97–6.82** ms/tok in every cell and BP-TP4 is 20.06–37.45. Takeaway 1 ("VL owns long
>   input, BP owns short input") is an artifact of the eager configs — graph-enabled VL is
>   fastest in every cell. See `leg-campaign/M11.1-FAIR-MATRIX-RESULT.md` (fair matrix v2).
> - **fid128 is a ~63-prompt-token cell** (626 tokens over 10 requests), not "~600 tok";
>   in2k ≈ 2,506 and in4k ≈ 4,936 prompt tokens per request.

Assembled 2026-12-11 06:30 +08 · Host tj-112 · Qwen3-8B · every number pulled from the
staged facts JSONLs (matrix rerun 19:54, ladder campaign 20:19–23:52, M11 A/B 00:02,
ladder-tune sweep 00:18–00:31). Provenance per row in
`leg-campaign/facts/tj-112/` + `leg-campaign/facts/local/`.

## A. Served legs × I/O ladder — decode ms/tok p50 (evalscope gsm8k200 general_qa,
10 reqs, greedy, P=1, cards 0–3, server-internal accounting)

| workload (prompt × gen) | BP-TP4 (InfiniLM native paged) | VL-TP4 (vendored mars vLLM, eager) |
|---|---|---|
| fid128 (~600 tok × 128) | **34.14** | 39.27 |
| in2k × 128 | 42.71 | **36.30** |
| in2k × 512 | 43.39 | **37.29** |
| in4k × 128 | 49.70 | **38.38** |
| in4k × 512 | 50.50 | **37.64** |

**Read:** BP-TP4 degrades +48% across the input ladder (34.1 → 50.5); VL-TP4 is flat
(39.3 → 37.6, −4%). BP wins only the fiducial cell; VL wins every cell at ≥2k input.
Sanity: gen_tokens exact (1280 / 5120) in all 8 cells; all rc=0.

## B. CP-TP4 captured harness — output ladder (cards 4–7; harness p50 per-step decode
wall, rank 0; NOT server-accounted; envelope P+N ≤ 512 positions by design, MAXLEN=512)

| cell | decode p50 | tree (md5) |
|---|---|---|
| gen32 (fid128 anchor, canonical observe) | 22.36 gate / 22.00–23.51 band | 425aded7 / 96191792 |
| gen64 | 22.41 / 22.44 | 425aded7 / 221d2092 |
| gen256 | **23.57** (was: timeout ×2 at 25/50 min pre-iter-4) | 96191792 (iter-4 L-lockstepspan) |
| in300_gen32 probe | ✖ timeout (425aded7, pre-lockstep) — re-runnable on 96191792 | — |

All sane cells bitwise-identical to TP4-eager + votes matched across ranks
(2556/2376-graph spans, 0 eager fallbacks). Input axis beyond ~512 positions is
engine-capped (documented design constraint, not a tuning gap).

## C. Production entry line (BP leg, client-side streaming accounting, fid128 probe,
hybrid-graphfix ISO, `--tp 4`, shared-arg A/B + tune sweep)

| config | decode ms/tok p50 |
|---|---|
| graph OFF (shipped default) | 36.93 |
| graph ON (`--enable-graph`) | 28.99 |
| graph ON + tune4 envs (`INFINI_MAX_NUM_BATCHED_TOKENS=4096`, `INFINI_LONG_PREFILL_THRESHOLD=2048`) | **27.03** |

Cumulative −26.8% from two env flips + one code lever (iters 3–4 in the campaign ledger).
tune4 is single-cell — confirm with repeats before citing as final (day's run-regime ±3–8%).

## D. Cross-leg context (tp=1, directional only)

BP 29.07 / VL 28.98 / CP 41.84 fiducial (server-internal); VL-prod tp=1 13.29
(client-side, full compiled-graph stack, F-M9-25) — the served-latency frontier.

## Caveats

1. Three accountings in one document: BP/VL rows server-internal (evalscope latency
   JSON), CP rows harness p50 per-step (single prompt, 32–256 tok), M11 rows client-side
   streaming. Cross-block comparisons are directional; within-block comparisons are exact.
2. Run-regime spread ±3–8% documented across the day (F-TP4-4 analogue); VL fid morning
   36.54 vs evening 39.27 adjudicated as regime (ladder VL cells straddle both).
3. Mixed-tree provenance inside the CP column is explicit per row (425aded7 = published
   frozen tag; 221d2092 = iter-3; 96191792 = iter-4); replay-semantics equivalence is
   attested by the canonical observes per tree (22.70 / 22.00, both gates-green).
4. Fillable gap: in300_gen32 on the iter-4 tree (~5 min cell) would give the CP column
   one input-axis point inside the 512 envelope.

## Takeaways

1. **VL-TP4 owns long-input served inference** (flat across the ladder); **BP-TP4 owns
   short-input** (34.1 fid) but pays +48% by in4k — the BP paged path's per-input-length
   cost is the top served-side engineering target.
2. **CP-TP4 (captured harness) holds ~22–23.6 ms/tok across its entire feasible output
   ladder** after iters 3–4 made capture economics flat — the instrument that proved
   host-dispatch elimination.
3. **The production entry needed only its own machinery**: `--enable-graph` + two env
   knobs = 36.93 → 27.03 (−26.8%), beating every TP4-served BP number at fid128 and the
   stated ≤ VL-TP4 bar.
