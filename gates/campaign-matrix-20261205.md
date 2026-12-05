# Campaign matrix — int8 campaign, tj-189 recreated pod, 2026-12-05

30B Qwen3-A3B TP4: InfiniLM graph+MEAR (GPUs 4-7) vs vLLM 0.30 enforce-eager (GPUs 0-3).
NOTE: vLLM ran --enforce-eager (graph-capture crashes natively on this pod placement); InfiniLM ran full graph mode.

| cell | load | vLLM TP4 (out tok/s) | InfiniLM TP4 graph+MEAR (out tok/s) | ratio |
|---|---|---|---|---|
| seq32s | short/32 greedy seq x32 | 11.6 | 75.2 | 6.5x |
| seq32 | amplified ~600-in/32 seq x32 | 12.0 | 62.9 | 5.2x |
| P8 | 8-mixed burst x4 | 36.0 | 190.1 | 5.3x |
| P32 | 32 concurrent short/32 x3 | 358.2 | 1267.9 | 3.5x |

235B int8 TP8 (InfiniLM graph+MEAR, GPUs 0-7): Mooncake 148-req @16k = 168.59 out-tok/s
(ratio 0.953 vs the frozen vLLM int8 TP8 denominator 176.9).
IG4 cells (235B TP8): seq32s 75.2 / seq32 62.9 / P8 190.1 / P32 1267.9 out-tok/s.
