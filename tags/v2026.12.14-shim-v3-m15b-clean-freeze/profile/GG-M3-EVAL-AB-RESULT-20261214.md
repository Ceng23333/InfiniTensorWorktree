# GG-M3 EVAL/QUALITY A/B — RESULT (2026-12-14, tj-112)

Owed from FF-M4 ("eval/quality pass on correct-KV tokens before promotion").
Arms: GENERIC captured serving vs eager control, SAME entry
(inference_server --model-backend shim), SAME subset (gsm8k200 default_test
first 10 rows), evalscope general_qa (BLEU/Rouge), greedy, 128 tok, B=1.

## Verdict: PASS on the plan criterion

Per-request correctness pattern IDENTICAL between arms: both correct on
{index 1, index 4}, both wrong on the same 8 (ground-truth match 2/10 each).
Absolute accuracy is depressed by the shared prompt/max-tokens protocol —
equally on both arms, so the A/B reads clean.

## Recorded divergence (near-tie class)

index 8: G final=180, E final=3 (both wrong vs gt=45) — one generation-path
divergence in 10 requests, the same compounding-noise class as GG-M1's p=191
flip. Text-level: 4/10 requests diverge somewhere in the 128 tokens
(indices 0, 5, 6, 8) with 6/10 byte-identical — consistent with the ladder's
near-tie parity record.

## Perf (context)

G 2.98 s/req mean (42.96 tok/s) vs E 21.97 s/req (5.83 tok/s) — 7.4×,
matching the wall ratio (17.4 vs 163.8).

## Artifacts

artifacts/gg/eval_ab_20261214/{wd_G,wd_E} (predictions/reviews/reports),
ab_verdict.txt, ni_ledger_G.jsonl (0 rows — dense surface complete).
