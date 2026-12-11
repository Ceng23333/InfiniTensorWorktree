# M11.1 — Served Graph Fair: fair matrix v2 (all served legs graph-enabled + CP-TP4 served column)

Assembled from campaign JSONL rows by `assemble_m11.1.py` (every number below is read from a
row file; none is hand-typed). Host tj-112 · Qwen3-8B · evalscope gsm8k200 general_qa · 10 requests,
greedy, P=1 · decode ms/tok p50 over requests, server-internal accounting.

Inputs: `m11.1-data/` = `artifacts/m9/m11_1_graphfair_sweep_20261211/` +
`artifacts/m9/m11_1_cp_tp4_column_20261211/` (today) and the eager references
`matrix_tp4_rerun_20261210` (19:54) / `matrix_tp4_ladder_20261210` (20:19–20:50, yesterday).
Section E is produced by `leg-campaign/m11_1_textcmp.py` (graph-on vs eager, per leg) and
`leg-campaign/m11_1_crossleg.py` (BP vs VL, cross-stack) from the evalscope prediction files.

## Summary

- **Gate (work item 4, CP-TP4 served column): MET — 5/5 cells sane.** A TP=4 captured server serves all 5 ladder cells;
  every row: evalscope rc 0, 10 requests, exact tokens, cross-rank votes ✔ on every step,
  captured-vs-eager parity ✔ at the cell's own context length, 0 lazy builds, 0 eager fallbacks.
- **Fair matrix: 15/15 cells sane** (BP graph-on 5, VL graph-on 5, CP-TP4 5).
- **Fastest leg in every cell: VL-TP4 graph-on.** BP-TP4 graph-on is 2.9× / 4.5× / 4.2× / 6.0× / 5.5× of VL across the ladder;
  CP-TP4 is 3.7× / 4.3× / 4.2× / 5.1× / 4.6× of VL.
- **CP-TP4 vs BP-TP4 (both graph-enabled):** fid128 +25.3%; in2k_128 -4.8%; in2k_512 -1.0%; in4k_128 -14.7%; in4k_512 -16.0% — slower at ~63-token prompts, level at 2.5k, faster at 4.9k.
- **Input sensitivity, fid128 → in4k×512 (decode p50):** BP graph-on +86.7% (eager +47.9%); VL graph-on -0.5%; CP-TP4 +25.1%.
- **CP-TP4 warm-up to serve the whole ladder from one server start:** 1616 s of graph capture (26.9 min), 1820 s incl. parity probes — a one-time per-server-start cost (vLLM graph-on: ready in 89–178 s).
- **Output integrity:** BP graph-on is byte-identical to its eager run (50/50 requests); VL graph-on
  differs from eager at near-tie tokens (25/50) but agrees with the independent BP stack exactly as
  often as VL-eager did (19/50 before and after) — the flips did not degrade outputs (section E).

## A-fair. Served legs × I/O ladder — GRAPH-ENABLED on every leg (decode ms/tok p50)

| workload (prompt × gen) | BP-TP4 graph-on | BP-TP4 eager (ref) | Δ | VL-TP4 graph-on | VL-TP4 eager (ref) | Δ | CP-TP4 captured (served) |
|---|---|---|---|---|---|---|---|
| fid128 (~63 tok × 128) | **20.06**  | 34.14 | -41.2% | **6.82**  | 39.27 | -82.6% | **25.15**  |
| in2k_128 (~2506 tok × 128) | **28.22**  | 42.71 | -33.9% | **6.27**  | 36.30 | -82.7% | **26.86**  |
| in2k_512 (~2506 tok × 512) | **28.53**  | 43.39 | -34.2% | **6.78**  | 37.29 | -81.8% | **28.25**  |
| in4k_128 (~4936 tok × 128) | **35.77**  | 49.70 | -28.0% | **5.97**  | 38.38 | -84.4% | **30.52**  |
| in4k_512 (~4936 tok × 512) | **37.45**  | 50.50 | -25.8% | **6.79**  | 37.64 | -82.0% | **31.45**  |

Cell verdict marks: fid128: BP ✔ VL ✔ CP ✔ · in2k_128: BP ✔ VL ✔ CP ✔ · in2k_512: BP ✔ VL ✔ CP ✔ · in4k_128: BP ✔ VL ✔ CP ✔ · in4k_512: BP ✔ VL ✔ CP ✔

Sanity per row = evalscope rc 0 ∧ 10 requests ∧ exact generated tokens (1280 / 5120) ∧ 0 errors;
CP rows additionally require cross-rank votes matched on every step and captured-vs-eager parity ✔
at the cell's context length.

## B. CP-TP4 served column — the gate (cards 4–7, capture-once server)

Surface: `tests/m11_cp_tp4_server.py` (md5 `a6c51830`) = arm-CP HTTP shell around the campaign's
`CapturedTP4` (md5 `96191792`, iter-4 L-lockstepspan tree, unmodified). Accounting: per request
decode = rank-0 decode-loop wall / nsteps; cell = p50 over the 10 requests.

| cell | prompt tok (mean) | decode p50 | step p50 (mean of reqs) | prefill ms/tok | e2e s | votes | parity short / long | gen tok |
|---|---|---|---|---|---|---|---|---|
| fid128 | 63 | **25.15** | 24.30 | 7.644 | 3.6 | ✔ | ✔ / ✔@344 | 1280 |
| in2k_128 | 2506 | **26.86** | 26.47 | 2.737 | 10.3 | ✔ | ✔ / ✔@2712 | 1280 |
| in2k_512 | 2506 | **28.25** | 27.65 | 2.963 | 21.8 | ✔ | ✔ / ✔@3096 | 5120 |
| in4k_128 | 4936 | **30.52** | 29.98 | 2.950 | 18.5 | ✔ | ✔ / ✔@5144 | 1280 |
| in4k_512 | 4936 | **31.45** | 30.62 | 2.856 | 30.2 | ✔ | ✔ / ✔@5560 | 5120 |

## C. CP-TP4 capture economics — per-position graph cost at served context lengths

| cell | positions warmed (<) | attn graphs / rank | eager fallbacks / rank | spans (this cell) | warm wall s | mean s / span | GPU used MiB (cards 4–7) | Δ MiB vs prev cell | KB / added graph | lazy builds in traffic |
|---|---|---|---|---|---|---|---|---|---|---|
| fid128 | 401 | [14436, 14436, 14436, 14436] | [0, 0, 0, 0] | 5 | 116.4 | 18.0 | [7343, 7341, 7341, 7341] | — | — | 0 |
| in2k_128 | 2777 | [99972, 99972, 99972, 99972] | [0, 0, 0, 0] | 36 | 668.2 | 17.6 | [9349, 9369, 9349, 9349] | +2006 | 24.0 | 0 |
| in2k_512 | 3173 | [114228, 114228, 114228, 114228] | [0, 0, 0, 0] | 6 | 156.6 | 19.7 | [9591, 9611, 9591, 9591] | +242 | 17.4 | 0 |
| in4k_128 | 5219 | [187884, 187884, 187884, 187884] | [0, 0, 0, 0] | 31 | 693.2 | 20.7 | [10865, 10865, 10865, 10889] | +1274 | 17.7 | 0 |
| in4k_512 | 5615 | [202140, 202140, 202140, 202140] | [0, 0, 0, 0] | 6 | 185.4 | 22.1 | [11133, 11133, 11133, 11157] | +268 | 19.3 | 0 |

## D. VL accounting check — is the same-prompt prefill probe cached?

The VL server computes decode = (full-generate e2e − max_tokens=1 prefill-probe e2e) / n. If
prefix caching made the second prefill free, decode would read low by probe/n. Residual =
e2e_mean − n × decode_mean should ≈ the probe prefill time when the full generate pays its own
prefill (it does in the eager ladder: in2k 0.106 s vs 0.098 probe; in4k 0.19 vs 0.16).

| cell | n | probe prefill s (mean) | residual s | residual / probe | max bias if cached (ms/tok) |
|---|---|---|---|---|---|
| fid128 | 128 | 0.032 | 0.026 | 0.81 | 0.25 (3.6% of p50) |
| in2k_128 | 128 | 0.097 | 0.097 | 1.00 | 0.76 (12.1% of p50) |
| in2k_512 | 512 | 0.102 | 0.102 | 1.00 | 0.20 (2.9% of p50) |
| in4k_128 | 128 | 0.162 | 0.163 | 1.00 | 1.27 (21.3% of p50) |
| in4k_512 | 512 | 0.163 | 0.163 | 1.00 | 0.32 (4.7% of p50) |

## E. Output integrity — did the graph flips change what the legs generate?

Same 10 prompts per cell, greedy. "Identical" = generated text byte-equal between the two runs
being compared (evalscope prediction files). A non-identical pair diverges at a near-tie token
into a different but coherent continuation (examples inspected).

**Each leg, graph-on vs its own eager run:**

| cell | BP-TP4 identical | BP mean common prefix | VL-TP4 identical | VL mean common prefix |
|---|---|---|---|---|
| fid128 | 10/10 | 100.0% | 7/10 | 73.7% |
| in2k_128 | 10/10 | 100.0% | 9/10 | 91.4% |
| in2k_512 | 10/10 | 100.0% | 2/10 | 56.9% |
| in4k_128 | 10/10 | 100.0% | 6/10 | 79.4% |
| in4k_512 | 10/10 | 100.0% | 1/10 | 44.3% |

Totals: BP **50/50 identical**, VL **25/50 identical** (graph-on vs eager).

**Across stacks (BP vs VL, an independent implementation of the same model) — is VL graph-on
less consistent with BP than VL-eager was?**

| cell | eager BP vs eager VL (yesterday) | graph-on BP vs graph-on VL (today) |
|---|---|---|
| fid128 | 6/10 identical, 72.6% prefix | 5/10 identical, 54.9% prefix |
| in2k_128 | 6/10 identical, 66.9% prefix | 7/10 identical, 75.5% prefix |
| in2k_512 | 1/10 identical, 38.1% prefix | 2/10 identical, 46.0% prefix |
| in4k_128 | 6/10 identical, 69.5% prefix | 4/10 identical, 58.5% prefix |
| in4k_512 | 0/10 identical, 36.7% prefix | 1/10 identical, 28.7% prefix |

Totals: eager-vs-eager **19/50**, graph-vs-graph **19/50** byte-identical.

## F. Readings computed from the rows

- **VL graph flip:** fid128 39.27 → **6.82** (-82.6%); in2k_128 36.30 → **6.27** (-82.7%); in2k_512 37.29 → **6.78** (-81.8%); in4k_128 38.38 → **5.97** (-84.4%); in4k_512 37.64 → **6.79** (-82.0%)
- **BP graph flip:** fid128 34.14 → **20.06** (-41.2%); in2k_128 42.71 → **28.22** (-33.9%); in2k_512 43.39 → **28.53** (-34.2%); in4k_128 49.70 → **35.77** (-28.0%); in4k_512 50.50 → **37.45** (-25.8%)
- **Per-cell winner (graph-enabled):** fid128 → VL; in2k_128 → VL; in2k_512 → VL; in4k_128 → VL; in4k_512 → VL
- **CP-TP4 vs best served leg (VL):** fid128 +268.9%; in2k_128 +328.1%; in2k_512 +316.4%; in4k_128 +411.2%; in4k_512 +363.5%
- **CP-TP4 vs BP-TP4 (both graph-enabled):** fid128 +25.3%; in2k_128 -4.8%; in2k_512 -1.0%; in4k_128 -14.7%; in4k_512 -16.0%
- **BP-TP4 vs VL-TP4 (both graph-enabled):** fid128 2.9×; in2k_128 4.5×; in2k_512 4.2×; in4k_128 6.0×; in4k_512 5.5×
- **Shim A/B anchor (06:34–06:39):** graph-off 34.38 → graph-on 19.67 (-42.8%); fair-sweep fid128 BP graph-on 20.06.

## G. Run log and incidents

- **I1 — CP column attempt 1 (07:24:44–07:28:13) failed on a response-envelope bug, not on the
  engine.** The server omitted `usage.total_tokens`; evalscope's pydantic `ModelUsage` rejected the
  first response and stopped (rc 1 after 1 request). The engine side was correct on that request
  (128 tokens, votes ✔, parity ✔ short + long@344). Fixed in the server; the driver's smoke now
  runs the response through evalscope's own parser (`model_output_from_openai`). Attempt-1
  artifacts kept at `m11_1_cp_tp4_column_20261211_attempt1_envelope_fail/`.
- **I2 — mock-engine test** (`tests/m11_cp_tp4_server_mocktest.py`, CPU only): all checks pass,
  including the two fail-closed paths (rank dies mid-request / inside a span build → 0.3 s, no
  hang) and a negative parity test (the gate fails on a divergent eager stream).
- **I3 — ssh resets (exit 255)** on this jump host; both chains are nohup-protected on the host
  and were tracked by completion markers.

## H. Corrections to earlier records (carried into the milestone)

- **P1** — the shim A/B ran 06:34:54–06:39, not 00:34.
- **P2** — fid128 prompts are ~63 tokens (626 over 10 requests), not "~600 tok".
- **P3** — M11's bar "≤ VL-TP4 39.27" was labelled "VL-TP4 (compiled graphs)" but that number
  came from the EAGER offline wrapper (`enforce_eager: true`; its server log has zero graph-capture
  lines). With graphs on, VL-TP4 measures **6.82** at fid128; graph-on BP-TP4 is therefore ~2.9×
  slower than the real graph-enabled VL, not 26% faster. The M11 bar is superseded by table A-fair.

## Interpretation

- **F-M11.1-1 — every earlier VL-TP4 matrix number was eager.** The one-line `enforce_eager` flip
  cuts VL decode by 82–84% in every cell and makes it flat across the I/O ladder. F-M9-25 had
  already shown the production `vllm serve` path is ~2.2× faster than the eager wrapper at tp=1;
  the TP=4 matrix never carried that into its VL column.
- **F-M11.1-2 — with dispatch removed, InfiniLM's remaining cost scales with input length.**
  Graphs take 26–41% off BP in every cell, but BP graph-on still pays +86.7% from ~63-token to 4.9k prompts while VL and CP-TP4 pay -0.5% and +25.1%. The fixed per-step dispatch cost M11 targeted is gone; what is left is a context-dependent term in the paged path — now the dominant lever for InfiniLM at TP=4.
- **F-M11.1-3 — the gap to vLLM is larger than M11 believed, and it is no longer a dispatch gap.**
  BP-TP4 graph-on is 2.9× / 4.5× / 4.2× / 6.0× / 5.5× of VL-TP4 graph-on across the ladder. M11 read a 26% lead over VL; the real comparison is a 3–6× deficit. *Hypothesis, not measured here:* the remainder is per-step kernel efficiency (compiled/fused vLLM kernels vs eager torch ops), which a trace can confirm.
- **F-M11.1-4 — per-position capture scales flat to 5.6k positions, at a price.** Span build time is 18–22 s per 65 positions in per-cell means (16–24 s over individual spans: about +20% from 0.4k to 5.6k positions) and memory is 17–24 KB per added graph — 202,140 attention graphs per rank and 11,133 MiB used on card 4 at 5.6k positions — so the iters 3–4 mechanisms hold at production context lengths. The price is 1616 s of capture before the first token of the largest cell — real per-server-start cost, an order of magnitude above the other legs' ready times.
- **F-M11.1-5 — the captured stack beats InfiniLM's paged path at long context.** CP-TP4 is level with BP graph-on at 2.5k (-4.8%, -1.0%) and decodes 14.7% / 16.0% faster at 4.9k, but +25.3% slower at ~63 tokens. What the rows show is a per-step cost that grows far more slowly with context (+25.1% across the input ladder) than InfiniLM's paged path (+86.7%). Which kernel carries that difference — attention, GEMM path, or collectives handling — is a trace question not measured here.
  It remains ~4–5× behind vLLM everywhere and needs the long warm-up, so it stays a diagnostic
  instrument with parity gates — not a production candidate as built.
- **F-M11.1-6 — the graph flips did not change output quality.** BP graph-on is byte-identical to
  eager on 50/50 requests. VL's compiled path diverges from eager at near-tie tokens (25/50),
  but agrees with the independent BP stack as often as VL-eager did (19/50 before and after).
- **F-M11.1-7 — harness walls are not served walls.** The campaign's 22.0–23.6 ms/tok (4-token prompt, per-step `decode_step` wall) reads **25.15** served at fid128: ~0.85 ms of that is the served path's per-step barrier + argmax (step p50 24.30 vs loop wall 25.15), the rest longer prompts and run regime. Quote harness numbers only as harness numbers.

**Human decisions this feeds (unchanged in kind):** ship/retag of any configuration; whether the
next InfiniLM lever is the context-dependent paged-path term (F-M11.1-2) rather than more graph
work; whether VL's compiled-path numerics (F-M11.1-6) need an accuracy evaluation beyond text
consistency.

## Reproduction (host tj-112, `shim-v3/`)

```bash
# BP/VL graph-on fair sweep (cards 0-3, 10 cells, ~28 min)
bash tests/run_m11_1_graphfair_sweep_20261211.sh
# CP-TP4 served column (cards 4-7, capture-once server :8813, 5 cells, ~47 min); waits for the sweep marker
bash tests/run_m11_1_cp_tp4_column_20261211.sh            # CP_WAIT_SWEEP=0 to skip the gate
# one cell on a fresh server:  CP_CELLS="in4k_512:<dset>:512:5600" bash tests/run_m11_1_cp_tp4_column_20261211.sh
# CPU-only self-test of the CP server (no GPU): ~9 s
bash -c 'source ../env_v3.sh && /opt/conda/bin/python tests/m11_cp_tp4_server_mocktest.py'
# re-assemble this document from the row files
python3 leg-campaign/assemble_m11.1.py leg-campaign/m11.1-data leg-campaign/M11.1-FAIR-MATRIX-RESULT.md
```

Server: `tests/m11_cp_tp4_server.py` md5 `a6c5183015ecff298df376b737343778`; frozen module `vendored_vllm/m9_tp4_captured.py` md5 `961917921f7603809944df17ae1c716c`
(iter-4 lever tree, unmodified; the published tag `v2026.12.10-shim-v3-m10-cptp4` = `425aded7…` was not touched).

## Caveats

1. **Three accountings under one roof** (unchanged from TP4-FULL-MATRIX): BP/VL decode is derived
   from host walls around whole `generate` calls; CP-TP4 decode is the per-step decode-loop wall of
   the served path. Within-leg deltas are exact; cross-leg comparisons are directional, and the
   cross-leg gap must be read with each leg's accounting in mind (see D for the VL probe term).
2. **Run-regime spread ±3–8%** is documented for this host/day (F-TP4-4 analogue); single cells.
3. **VL eager references are from yesterday evening** (19:54 fid128, 20:19–20:50 ladder); BP/VL
   graph-on cells and the CP column are from today. The shim A/B re-anchor (34.38 vs 34.14) showed
   the regime is stable across the night.
4. **CP-TP4 is a capture-once server:** per-(layer, s) attention graphs accumulate across cells
   (increasing context order). Decode walls do not depend on how many graphs are live, but the
   warm-up cost in C is a real per-server-start cost at that context length.
5. **CP-TP4 prefill is chunked** (1024 tokens through the same eager `TP4Rank.forward`); the parity
   probes compare captured vs eager decode on top of an identical prefill.
6. **fid128 is a ~63-token-prompt cell** (626 tokens over 10 requests) — TP4-FULL-MATRIX.md's
   "~600 tok" was a 10× transcription error, corrected here (P2).

