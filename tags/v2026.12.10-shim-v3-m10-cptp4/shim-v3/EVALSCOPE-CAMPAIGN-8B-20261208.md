# EVALSCOPE CAMPAIGN — 3 legs on Qwen3-8B, latency-first record (2026-12-08 night)

Scope per direction: minimal workload, N=10 samples, latency as the primary
metric (full-metric demand withdrawn). Infrastructure: evalscope 1.14.1
(air-gapped install from staged wheels), GSM8K-10 via general_qa local dataset
(/private/zenghua/evaldata/gsm8k200), all three legs behind OpenAI-compatible
greedy servers (tests/eval_8b_server.py), runner tests/run_evalscope_8b.sh.

## PRIMARY METRIC — latency (single-stream, I=128 O=128 P=1, greedy)

Source: tests/campaign_io_8b.py (clean per-step timing, no server accounting)
— artifacts/postfix/camp_io_8b_{A,C,B}.json.

| Leg | Engine | ms/tok decode | vs native HF |
|---|---|---|---|
| A | native torch+HF (eager) | 96.51 | 1.00x |
| B | native InfiniLM TP1 | 40.53 (incl prefill) | 2.38x faster |
| C | shim, profiled captured | **25.82** | **3.74x faster** |

Sanity cross-check from the evalscope GSM8K run's own server-side generation
log: leg B 512 tok in 17.4 s = 34 ms/tok incl prefill — consistent with the
40.53 number above.

## Secondary observations (evalscope GSM8K-10 run, N=10, O=128 cap)

- numeric-acc: **0/10 on ALL three legs** — a fair three-way null: the 128-
  token budget expires mid-CoT before the final answer on every engine
  (stop_reason=max_tokens on every sample). Not a differentiator; with O=128
  a CoT-style prompt cannot reach "#### answer". The prompt_template override
  via dataset_args did NOT take effect (template is BenchmarkMeta-level;
  needs a subclassed adapter) — noted for a future O>=512 run.
- evalscope-recorded perf_metrics.latency per record grows cumulatively per
  request (~identical growth in legs B and C, e.g. 5.0 -> 36.7 s) — a
  client/server accounting artifact, NOT engine behavior; do not use these
  numbers. The campaign_io numbers above are the latency record.

## Server findings (ledger)

1. infinicore device context is THREAD-LOCAL: ThreadingHTTPServer crashes the
   leg-C server with infini::rt SetDevice error 700 after a few requests.
   Use a single-threaded HTTPServer (P=1 anyway). Fixed in
   tests/eval_8b_server.py.
2. Re-prefill into an already-captured decoder corrupts (capture-before-
   prefill bakes ic allocator addresses); the serving pattern is per-request
   decoder REBUILD: new cache -> prefill -> capture -> steps -> drop
   (0.3-1.1 s/request, gate-proven order).
3. evalscope local-HF model path imports modelscope (libmpi.so.40 missing on
   pod) — legs are served through the API path instead; all three legs use
   the identical HTTP contract, which also makes the comparison apples-to-
   apples.

## Evidence
- workdir/evalscope_leg{A,B,C}/20261208_22*/{reports,predictions,reviews}
- artifacts/postfix/camp_io_8b_{A,C,B}.json (latency record)
- logs/postfix/es_campaign_run.log, es_leg{A,B,C}*.log, camp_io_8b_*.log
