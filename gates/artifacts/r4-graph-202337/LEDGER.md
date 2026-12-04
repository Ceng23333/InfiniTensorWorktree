[20:23:37] R4 (graph) launch candidate: GEMM=torch_async AR=torch EXTRA='--enable-graph' COMPILE_MAX_SEQ=1024
candidate pid 337869 at 20:23:37 MAXB=32 CACHELEN=16384 NBLOCKS=1024 MAXNEW=2048 GEMM=torch_async MOE=hcop AR=torch EXTRA='--enable-graph'
[20:31:48] candidate READY after ~490s; cmdline: --max-batch-size 32 --max-cache-len 16384 --enable-graph 
[20:31:48] smoke: {"id":"cmpl-9837196b287b49d9ab2ae70d18a29d9d","object":"chat.completion","created":1796301108,"model":"Qwen3-30B-A3B-Instruct-2507","system_fingerprint":null,"choices":[{"index":0,"message":{"role":"a
[20:31:48] probe 16 tok: 0.31s -> The sky appears blue during the day because molecules in the Earth's a | out 16
[20:31:49] probe 32 tok: 0.43s -> The sky appears blue during the day because molecules in the Earth's a | out 32
[20:31:49] probe 64 tok: 0.7s -> The sky appears blue during the day because molecules in the Earth's a | out 64
[20:31:50] golden 8x (amplified, greedy): {"cycle": 999, "ts": "20:31:49", "kind": "golden", "n": 8, "fails": 0, "identical": true, "min_len": 109, "lat": [0.803, 0.79, 0.801, 0.8, 0.8, 0.8, 0.799, 0.798], "sample": "### **1. Paged Key-Value Caching and Its Role
[20:31:53] P32: SUMMARY {"tok_s_median": 1372.9326883857002, "tok_s_best": 1381.273359134451, "fails_total": 0}
[20:31:55] P8:  SUMMARY {"tok_s_median": 402.9843867928954, "tok_s_best": 406.5111270372562, "fails_total": 0}
[20:32:08] seq32 short: SEQ n=32 ok=32 fails=0 tok/s=78.2 p50=0.41s in_tok=20
[20:32:08] traps so far: 0
[20:32:08] === Mooncake gate (148 reqs) vs re-locked baseline ===
candidate streaming probe: SSE-OK
=== gate run 1/2: vLLM re-locked TP4 ===
[20:32:08] gate run label=vllm-tp4 url=http://127.0.0.1:8400 trace=mooncake_gate_p10_120s_s5.jsonl stream=1 -> /root/zenghua/qwen3-transfer/worktree/gates/artifacts/mooncake-gate-20261203/vllm-tp4-203208
[20:34:46] aiperf rc=0
vllm-tp4: reqs=148.0 out_tok/s=205.71160178703784 in_tok/s=6753.466888545645 lat_p50=1596.7829924999999ms p99=11468.88449492ms ttft_p50=643.060928ms errors=None
=== gate run 2/2: InfiniLM TP4 ===
[20:34:47] gate run label=infinilm-tp4 url=http://127.0.0.1:8300 trace=mooncake_gate_p10_120s_s5.jsonl stream=1 -> /root/zenghua/qwen3-transfer/worktree/gates/artifacts/mooncake-gate-20261203/infinilm-tp4-203447
[20:37:21] aiperf rc=0
infinilm-tp4: reqs=148.0 out_tok/s=171.85359715351623 in_tok/s=5585.866767578272 lat_p50=4963.317849999999ms p99=87963.14984545001ms ttft_p50=1111.2324845ms errors=None
post-run: candidate traps=0 alive=1
=== post-run determinism: 8x SHORT prompt (strict) ===
ident8 http://127.0.0.1:8300 prompt=short in_tok=20 wall=0.6s distinct=1/8 -> IDENTICAL
  [0] x8: "The sky appears blue during the day because molecules in the Earth's a"
=== post-run determinism: 8x amplified 564-tok (informational, F13) ===
{"cycle": 999, "ts": "20:37:22", "kind": "golden", "n": 8, "fails": 0, "identical": false, "min_len": 109, "lat": [0.771, 0.759, 0.77, 0.77, 0.769, 0.769, 0.769, 0.769], "sample": "### **1. Paged Key-
amplified probe rc=2 (0 = 8/8 identical; informational on this stack)

## VERDICT
GATE (zero errors + zero traps + alive + 8x short-prompt identical): **PASS**
errors: vllm=None infinilm=None | traps=0 alive=1 short_identical_rc=0 amplified_identical_rc=2
output-token-throughput ratio candidate/vLLM: **0.835** (promotion precondition >= 0.50: MET)
request-throughput ratio: 0.827
out tok/s: vllm=205.7 infinilm=171.9 | in tok/s: vllm=6753 infinilm=5586
latency p50 ms: vllm=1597 infinilm=4963 | ttft p50 ms: vllm=643 infinilm=1111
[20:37:23] GATE DONE -> /root/zenghua/qwen3-transfer/worktree/gates/artifacts/mooncake-gate-20261203/GATE_REPORT.md
[20:37:23] === campaign (seq32s seq32 P8 P32) ===
20:37:32 cell vllm-seq32s done in 9s traps=0
20:37:43 cell vllm-seq32 done in 11s traps=0
20:37:46 cell vllm-P8 done in 3s traps=0
round 0: 32/32 ok, 1024 tok in 0.5s = 2080.6 tok/s
round 1: 32/32 ok, 1024 tok in 0.4s = 2298.5 tok/s
round 2: 32/32 ok, 1024 tok in 0.5s = 2002.9 tok/s
SUMMARY {"tok_s_median": 2080.556312538269, "tok_s_best": 2298.5218149844427, "fails_total": 0}
20:37:47 cell vllm-P32 done in 1s traps=0
pre-cell golden:
{"cycle": 900, "ts": "20:37:47", "kind": "golden", "n": 8, "fails": 0, "identical": false, "min_len": 109, "lat": [0.803, 0.79, 0.801, 0.802, 0.8, 0.801, 0.8, 0
20:38:01 cell infinilm-seq32s done in 13s traps=0
20:38:17 cell infinilm-seq32 done in 16s traps=0
20:38:20 cell infinilm-P8 done in 3s traps=0
round 0: 32/32 ok, 1024 tok in 0.7s = 1377.7 tok/s
round 1: 32/32 ok, 1024 tok in 0.7s = 1392.5 tok/s
round 2: 32/32 ok, 1024 tok in 0.8s = 1358.1 tok/s
SUMMARY {"tok_s_median": 1377.6681645246624, "tok_s_best": 1392.537980911547, "fails_total": 0}
20:38:23 cell infinilm-P32 done in 3s traps=0
post-cell golden:
{"cycle": 901, "ts": "20:38:23", "kind": "golden", "n": 8, "fails": 0, "identical": false, "min_len": 109, "lat": [0.754, 0.753, 0.753, 0.741, 0.753, 0.752, 0.7
# Campaign matrix — tj-189

# Campaign 2026-12-03 20:37:23 — tj-189 — cells: seq32s (short/32 greedy x32), seq32 (amplified ~600-in/32 x32), P8 (mixed burst x4 rounds), P32 (32 concurrent short/32 x3)
vLLM: "max_model_len":16384  InfiniLM: --max-batch-size 32 --max-cache-len 16384 --enable-graph  env=INFINILM_TP_AR_BACKEND=torch INFINILM_MARS_GEMM_BACKEND=torch_async INFINILM_EXTRA_ARGS=--enable-graph 

| cell | load | vLLM TP4 (out tok/s) | InfiniLM TP4 (out tok/s) | ratio |
|---|---|---|---|---|
| seq32s | short/32 greedy seq x32 | 114.7 | 79.6 | 0.694 |
| seq32 | amplified ~600-in/32 seq x32 | 94.1 | 65.3 | 0.694 |
| P8 | 8-mixed burst x4 | 279.3 | 36.1 | 0.129 |
| P32 | 32 concurrent short/32 x3 | 2080.6 | 1377.7 | 0.662 |
[20:38:23] CAMPAIGN DONE
[20:38:23] R4 (graph) DONE. traps total: 0. artifacts: /root/zenghua/qwen3-transfer/worktree/gates/artifacts/r4-graph-202337
