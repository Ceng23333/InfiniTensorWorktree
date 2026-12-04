[18:03:00] R4 (eager) launch candidate: GEMM=torch_async AR=infiniccl EXTRA='' COMPILE_MAX_SEQ=default
candidate pid 307808 at 18:03:00 MAXB=32 CACHELEN=16384 NBLOCKS=1024 MAXNEW=2048 GEMM=torch_async MOE=hcop AR=infiniccl EXTRA=''
[18:10:20] candidate READY after ~440s; cmdline: --max-batch-size 32 --max-cache-len 16384 
[18:10:22] smoke: {"id":"cmpl-8e7c65f0fdb247c6ab1d7af61bf41a53","object":"chat.completion","created":1796292622,"model":"Qwen3-30B-A3B-Instruct-2507","system_fingerprint":null,"choices":[{"index":0,"message":{"role":"a
[18:10:25] probe 16 tok: 2.66s -> The sky appears blue during the day because molecules in the Earth's a | out 16
[18:10:30] probe 32 tok: 5.22s -> The sky appears blue during the day because molecules in the Earth's a | out 32
[18:10:41] probe 64 tok: 10.96s -> The sky appears blue during the day because molecules in the Earth's a | out 64
[18:10:46] golden 8x (amplified, greedy): {"cycle": 999, "ts": "18:10:41", "kind": "golden", "n": 8, "fails": 0, "identical": false, "min_len": 109, "lat": [5.484, 5.309, 5.483, 5.482, 5.482, 5.482, 5.48, 5.479], "sample": "### **1. Paged Key-Value Caching and I
[18:11:03] P32: SUMMARY {"tok_s_median": 185.30684959734393, "tok_s_best": 188.44832773322358, "fails_total": 0}
[18:11:19] P8:  SUMMARY {"tok_s_median": 48.38703651062346, "tok_s_best": 48.59570464557203, "fails_total": 0}
[18:14:05] seq32 short: SEQ n=32 ok=32 fails=0 tok/s=6.2 p50=5.16s in_tok=20
[18:14:05] traps so far: 0
[18:14:05] === Mooncake gate (148 reqs) vs re-locked baseline ===
candidate streaming probe: SSE-OK
=== gate run 1/2: vLLM re-locked TP4 ===
[18:14:05] gate run label=vllm-tp4 url=http://127.0.0.1:8400 trace=mooncake_gate_p10_120s_s5.jsonl stream=1 -> /root/zenghua/qwen3-transfer/worktree/gates/artifacts/mooncake-gate-20261203/vllm-tp4-181405
[18:16:42] aiperf rc=0
vllm-tp4: reqs=148.0 out_tok/s=209.2474708124363 in_tok/s=6753.533746632818 lat_p50=1752.6313054999998ms p99=16222.872664810004ms ttft_p50=702.727757ms errors=None
=== gate run 2/2: InfiniLM TP4 ===
[18:16:42] gate run label=infinilm-tp4 url=http://127.0.0.1:8300 trace=mooncake_gate_p10_120s_s5.jsonl stream=1 -> /root/zenghua/qwen3-transfer/worktree/gates/artifacts/mooncake-gate-20261203/infinilm-tp4-181642
[18:21:35] aiperf rc=0
infinilm-tp4: reqs=148.0 out_tok/s=88.97243419534321 in_tok/s=2870.3698998113814 lat_p50=46372.194742499996ms p99=182229.60540303ms ttft_p50=2659.8255099999997ms errors=None
post-run: candidate traps=0 alive=1
=== post-run determinism: 8x SHORT prompt (strict) ===
ident8 http://127.0.0.1:8300 prompt=short in_tok=20 wall=5.1s distinct=1/8 -> IDENTICAL
  [0] x8: "The sky appears blue during the day because molecules in the Earth's a"
=== post-run determinism: 8x amplified 564-tok (informational, F13) ===
{"cycle": 999, "ts": "18:21:40", "kind": "golden", "n": 8, "fails": 0, "identical": true, "min_len": 109, "lat": [5.166, 5.324, 5.324, 5.323, 5.164, 5.323, 5.323, 5.32], "sample": "### **1. Paged Key-
amplified probe rc=0 (0 = 8/8 identical; informational on this stack)

## VERDICT
GATE (zero errors + zero traps + alive + 8x short-prompt identical): **PASS**
errors: vllm=None infinilm=None | traps=0 alive=1 short_identical_rc=0 amplified_identical_rc=0
output-token-throughput ratio candidate/vLLM: **0.425** (promotion precondition >= 0.50: NOT MET)
request-throughput ratio: 0.425
out tok/s: vllm=209.2 infinilm=89.0 | in tok/s: vllm=6754 infinilm=2870
latency p50 ms: vllm=1753 infinilm=46372 | ttft p50 ms: vllm=703 infinilm=2660
[18:21:46] GATE DONE -> /root/zenghua/qwen3-transfer/worktree/gates/artifacts/mooncake-gate-20261203/GATE_REPORT.md
[18:21:46] === campaign (seq32s seq32 P8 P32) ===
18:21:55 cell vllm-seq32s done in 9s traps=0
18:22:05 cell vllm-seq32 done in 10s traps=0
18:22:08 cell vllm-P8 done in 3s traps=0
round 0: 32/32 ok, 1024 tok in 0.5s = 2257.4 tok/s
round 1: 32/32 ok, 1024 tok in 0.4s = 2299.2 tok/s
round 2: 32/32 ok, 1024 tok in 0.4s = 2281.2 tok/s
SUMMARY {"tok_s_median": 2281.2347209224013, "tok_s_best": 2299.1813331820163, "fails_total": 0}
18:22:09 cell vllm-P32 done in 1s traps=0
pre-cell golden:
{"cycle": 900, "ts": "18:22:10", "kind": "golden", "n": 8, "fails": 0, "identical": true, "min_len": 109, "lat": [5.309, 5.121, 5.307, 5.307, 5.305, 5.31, 5.31,
18:24:55 cell infinilm-seq32s done in 160s traps=0
18:27:36 cell infinilm-seq32 done in 161s traps=0
18:28:09 cell infinilm-P8 done in 33s traps=0
round 0: 32/32 ok, 1024 tok in 5.4s = 189.9 tok/s
round 1: 32/32 ok, 1024 tok in 5.3s = 194.0 tok/s
round 2: 32/32 ok, 1024 tok in 5.4s = 191.0 tok/s
SUMMARY {"tok_s_median": 191.01973139886172, "tok_s_best": 193.9590572118094, "fails_total": 0}
18:28:25 cell infinilm-P32 done in 16s traps=0
post-cell golden:
{"cycle": 901, "ts": "18:28:25", "kind": "golden", "n": 8, "fails": 0, "identical": false, "min_len": 109, "lat": [5.186, 5.346, 5.346, 5.346, 5.345, 5.345, 5.3
# Campaign matrix — tj-189

# Campaign 2026-12-03 18:21:46 — tj-189 — cells: seq32s (short/32 greedy x32), seq32 (amplified ~600-in/32 x32), P8 (mixed burst x4 rounds), P32 (32 concurrent short/32 x3)
vLLM: "max_model_len":16384  InfiniLM: --max-batch-size 32 --max-cache-len 16384  env=INFINILM_MARS_GEMM_BACKEND=torch_async INFINILM_EXTRA_ARGS= 

| cell | load | vLLM TP4 (out tok/s) | InfiniLM TP4 (out tok/s) | ratio |
|---|---|---|---|---|
| seq32s | short/32 greedy seq x32 | 115.0 | 6.4 | 0.056 |
| seq32 | amplified ~600-in/32 seq x32 | 94.8 | 6.3 | 0.066 |
| P8 | 8-mixed burst x4 | 277.8 | 19.9 | 0.072 |
| P32 | 32 concurrent short/32 x3 | 2281.2 | 191.0 | 0.084 |
[18:28:31] CAMPAIGN DONE
[18:28:31] R4 (eager) DONE. traps total: 0. artifacts: /root/zenghua/qwen3-transfer/worktree/gates/artifacts/r4-eager-180300
