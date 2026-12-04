# Campaign matrix — tj-189

# Campaign 2026-12-03 20:37:23 — tj-189 — cells: seq32s (short/32 greedy x32), seq32 (amplified ~600-in/32 x32), P8 (mixed burst x4 rounds), P32 (32 concurrent short/32 x3)
vLLM: "max_model_len":16384  InfiniLM: --max-batch-size 32 --max-cache-len 16384 --enable-graph  env=INFINILM_TP_AR_BACKEND=torch INFINILM_MARS_GEMM_BACKEND=torch_async INFINILM_EXTRA_ARGS=--enable-graph 

| cell | load | vLLM TP4 (out tok/s) | InfiniLM TP4 (out tok/s) | ratio |
|---|---|---|---|---|
| seq32s | short/32 greedy seq x32 | 114.7 | 79.6 | 0.694 |
| seq32 | amplified ~600-in/32 seq x32 | 94.1 | 65.3 | 0.694 |
| P8 | 8-mixed burst x4 | 279.3 | 36.1 | 0.129 |
| P32 | 32 concurrent short/32 x3 | 2080.6 | 1377.7 | 0.662 |
