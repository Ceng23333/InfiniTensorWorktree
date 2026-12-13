# CAMPAIGN — minimal workload I=128 O=128 P=1, three legs, Qwen3-8B (2026-12-08)

Deterministic fixed prompt (tokenizes to 126 ids, truncated to I=128 for
legs A/C; leg B tokenizes the same text), greedy, 128 new tokens, concurrency 1.
Script tests/campaign_io_8b.py (one process per leg); runner
/tmp/run_io_camp.sh (serialized). Evidence:
artifacts/postfix/camp_io_8b_{A,C,B}.json, logs/postfix/camp_io_8b_*.log.

## Results

| Leg | Engine | ms/tok |
|---|---|---|
| A | native torch+HF (eager) | **96.51** (decode) |
| B | native InfiniLM TP1 static | **40.53** (incl prefill) |
| C | shim, profiled captured | **25.82** (decode, steady-state; alloc-free) |

C is 3.74x faster than native HF decode; below InfiniLM even against B's
incl-prefill accounting.

## Output / parity note
The synthetic prompt is a repetitive echo pattern, so all three legs continue
the cycle — but a step-0 greedy near-tie flips the phase (A resumes at
"brown", B/C at "quick"/" The quick"). Token-level parity is therefore NOT a
meaningful metric on this workload; latency is. Content parity was already
established on the real-prompt campaign (CAMPAIGN-8B-20261208: C==B
continuation, L4b gate captured==shim-eager bitwise 15/15).

## Server-pattern finding (leg C)
Re-prefilling into an ALREADY-CAPTURED decoder (capture-before-prefill,
cache.reset per request) silently corrupts and then native-crashes on the
second request — captured ic graphs bake allocator addresses the eager
prefill reuses. The correct serving pattern is per-request decoder REBUILD
(preload weights once; per request: new cache -> prefill -> capture -> steps,
then drop the decoder): 0.3-1.1 s per request build, gate-proven ordering,
verified correct across 3 sequential requests (probe_eval_pattern.py p2).

## Next
- evalscope proper (installed 1.14.1 on tj-yklw from staged wheels, air-gapped)
  on GSM8K-200 via general_qa local dataset (staged at
  /private/zenghua/evaldata/gsm8k200), leg A native HF + legs B/C through
  OpenAI-compatible greedy servers (tests/eval_8b_server.py, uses the
  per-request rebuild pattern).
- Sweep P=2/4/8 once the single-stream baseline is frozen.
