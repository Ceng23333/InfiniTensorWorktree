# Mooncake-trace aiperf GATE 鈥?tj-189 鈥?2026-12-03 20:32:08
trace: mooncake_gate_p10_120s_s5.jsonl  (148 requests)
baseline: {"object":"list","data":[{"id":"Qwen3-30B-A3B-Instruct-2507","object":"model","c
candidate: {"object":"list","data":[{"id":"Qwen3-30B-A3B-Instruct-2507","object":"model","c
candidate cmdline: --tp 4 --max-batch-size 32 --max-cache-len 16384 --num-blocks 1024 --max-new-tokens 2048 --enable-graph 
candidate env: INFINI_FA_INGRAPH=decode INFINILM_TP_AR_BACKEND=torch INFINILM_MARS_GEMM_BACKEND=torch_async INFINILM_EXTRA_ARGS=--enable-graph 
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
