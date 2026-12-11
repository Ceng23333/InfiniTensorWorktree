# CP TP=4 campaign re-run — frozen tag v2026.12.10-shim-v3-m10-cptp4

Label `m10-rerun-20261210-1739` · host tj-112 (cards 4-7) · 2026-12-10
Tree: vendored_vllm/m9_tp4_captured.py md5 `425aded77e6087fb03a168381390bd6b`
(guarded by the script; every run re-fingerprinted the same md5).

## Result

5 independent unprofiled observes through `tests/m9tp4_observe.sh`
(same gates as the campaign: captured == TP4-eager bitwise, votes match
across ranks, 32 tokens / 31 steps x 4 ranks, 73 graphs live per rank).
`cp_tp4_decode_ms_tok` = p50 per-step decode wall, rank 0:

| run | ms/tok | p50 per rank |
|---|---|---|
| 1 | 22.16 | 22.165 / 22.091 / 22.072 / 22.170 |
| 2 | 22.68 | 22.676 / 22.578 / 22.557 / 22.598 |
| 3 | 22.74 | 22.742 / 22.640 / 22.693 / 22.628 |
| 4 | 22.75 | 22.746 / 22.792 / 22.624 / 22.714 |
| 5 | 24.12 | 24.116 / 24.110 / 23.960 / 24.032 |

**median 22.74 · mean 22.89 · stdev 0.65 · spread 8.8% · goal ≤ 33.79 met in 5/5 runs.**

Context: baseline pin 154.64 → iter-1 L-capstream 65.69 → iter-2 L-capattn
22.36 (gate) → this re-run median 22.74. **-85.3% vs baseline**, reproducing
the gate value within 1.7% at the median.

## Reading

- The result on the frozen tree is stable and reproducible. All ranks move in
  lockstep within a run (max intra-run rank spread ~0.1 ms) and the whole
  run shifts together between runs (22.1 ... 24.1): this is the run-level
  regime behaviour recorded as **F-TP4-4**, not within-run jitter. It is well
  inside the campaign's 10% baseline tolerance and far from the goal line.
- Each observe also recomputes the TP4-eager reference in-process; the
  captured stream is bitwise identical to it in every run.
- No lever, baseline or ledger was touched: this is a characterization of
  the published tree, not a campaign iteration. No budget consumed.

## Files

- `rerun_result.json` — machine-readable summary (values + stats)
- `summary.txt` — per-run rc, value, wall, graphs-live, md5, observe json
- `values.txt` — the 5 raw values
- Observe artifacts: `leg-campaign/cp-tp4/observes/obs_20261210{173903,174125,
  174311,174454,174638}.{json,log}`

## Known cost (unchanged, from the tag's RESULT.md)

**F-TP4-6**: the L-capattn graph set is built lazily inside decode step 1 —
a one-time ~24.7 s warm-up per process (2556 captures x 4 ranks). It is
invisible to the p50 metric (steady-state min ~21.5 ms) but real for
time-to-first-token. Follow-up lever, not spent: pre-build at startup / build
from the seed watermark instead of s 0..70.

Metric caveat: harness per-step decode wall at 32 tokens, not a
served-latency benchmark.
