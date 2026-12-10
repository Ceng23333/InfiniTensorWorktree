# refs/ — golden parity references (G-INV-1)

Source: `../infini-torch-shim/artifacts/perf-matrix-20261205/s1/parity_{qs,long}.json`
(shim-inferengine M4-S1 T2/T3, PP4, `parity: 1/1`). Each file carries `text` (the
Dec-5 known-good shim-leg continuation) and `ref` (the reference it was judged
against) — `text == ref` is the byte-exact property G-INV-1 asserts.

- `parity_qs.json` — prompt "The capital of France is" → `" Paris.  True or False? ..."`
- `parity_long.json` — long prompt (11× quick-brown-fox), 298 prompt tokens; the
  spec's `long` parity anchor.

Copied verbatim on M0; md5s recorded in `snapshots/shim-v3-m0/manifest.md5`.
Anything that changes these files rejects itself: parity is byte-exact or it
fails.
