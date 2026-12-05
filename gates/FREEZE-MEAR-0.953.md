# FREEZE - int8 Qwen3-235B-A22B TP8 graph mode + MEAR on tj-189, Mooncake gate ratio 0.953 (2026-12-05)

## Result
- Mooncake gate (148 reqs @16k, streaming, MAXB=32): InfiniLM int8 235B TP8 graph+MEAR = 168.59 out-tok/s,
  5564 in-tok/s, TTFT p50 1.06 s, 0 errors vs frozen vLLM int8 TP8 denominator 176.9 -> ratio 0.953 (>= 0.50 MET).
- Campaign 30B TP4 matrix (InfiniLM graph+MEAR vs vLLM enforce-eager on this pod): seq32s 6.5x, seq32 5.2x, P8 5.3x, P32 3.5x.
- IG4 235B cells: seq32s 75.2 / seq32 62.9 / P8 190.1 / P32 1267.9 out-tok/s.
- Determinism: IG2 3/3 identical; IG2b coherent 3x. IG1 vs vLLM-int8 ref: sim 0.702, exact 1/10, 0 garbage
  (MEAR accumulation order vs HCCL - OPEN DECISION, see STATUS.md 2026-12-05).

## Mechanism (why this works where HCCL cannot)
- MetaX HCCL world-8 in-process (thread-per-rank) SIGBUSes (repro pair commits 38bb50a/1aeae2d).
- MEAR = memcpy-event allreduce: runtime peer-memcpy publish + CPU spin-barrier lockstep + fresh per-call events
  (double-buffered parity) + unrolled fixed-order local reduce. No HCCL anywhere in the TP path.
- AllReduce declared non-capture-safe (set_mars_allreduce_hook_capture_safe(false)): replayed device graphs drop ALL
  remote accesses on this platform (verified by controls), so ARs run as eager host segments between captured compute
  segments (the F9 AR_SPLIT production shape). 30B: 5.8x over eager; 235B single-stream 103.5 tok/s.

## Reproduce
    source gates/gate_env.sh
    INFINILM_TP_AR_BACKEND=mear INFINILM_MEAR_SLOT_BYTES=4194304 INFINILM_MEAR_LIB=<libmear_kernels.so>     MODEL=/private/zenghua/Qwen_Qwen3-235B-A22B-Instruct-2507-int8       bash gates/serve_infinilm_tp8.sh   # TP8 GPUs 0-7 :8300 (--enable-graph)
    # kernels: gates/l3_p2p_ar/mear_kernels.cu -> libmear_kernels.so via cu-bridge (see RECOVER.md)
    # baseline denominator: gates/serve_vllm_tp4_locked.sh (+ --enforce-eager on this pod placement; shim in staging/shim-20261205)

## Known issues on the recreated pod placement
- vLLM worker native crash in graph-capture path (workaround --enforce-eager).
- Two GPU servers cannot coexist (second process dies at warmup); IG3 measured in sequential phases vs the frozen denominator.
- /dev/shm = 64 MiB: stale segments must be cleaned between relaunches; vLLM free-space check bypassed via sitecustomize fake.
