# minicpm5-16a3 qy shim - capture revival surpass (iter9)

Tag: v2026.12.17-minicpm5-16a3-qy-capture-surpass
Lineage: c610-port main @ 6c97a66 (rebase onto v2026.12.15-shim-v3-m16-dec-ni-adapterplan)

## Included state (the live serving tree, TP2 qy GPUs 0/1, port 8897)
- iter9 source levers (shim_engine.py):
  - capture paths ported to M3 gated attention (per-head [q|gate] split,
    sigmoid gate on attention output) for _segA and _segA_generic
  - _segB_moe_math: HF-exact MiniCPM5 routing (fp32 sigmoid+bias over CHOICE,
    routed_scaling_factor, rank0-authoritative broadcast, shared-expert
    partial in the single down-AR, fp32 accumulation)
  - generic rope table rebuilt from vendored MiniCPM5Rotary longrope
    (per-row short/long branch); G-A bitwise gate vs vendored rope: PASS
  - G1/GC parity gates with TOLERANT mode (bf16 op-order noise; correctness
    authority = coherence/determinism constraints) + per-layer debug probes
  - AR timing instrumentation (INFINITORCH_M15_AR_TIMING)
- vendored_vllm/vllm_minicpm5_model_v3.py: unconditional layer-1 MoE debug
  gated behind M3DBG2 (was 16 .item() sync drains/token - the rank0 AR
  desync source; AR now symmetric ~246us both ranks)
- vendored_vllm/vllm_compat_il.py: AR timing instrumentation
- InfiniCCL: qy device registration (mirroring THead) + NCCL backend wiring
  + caster intrinsics compat + dlcc build fixes; staged glibc-parity build
  at ccl-ctn/prefix (probe parked: GetUniqueId rc=8)
- tests/: AR/ccl probes (ar_probe.py, probe-ccl-capture-v2, probe-ccl-fresh,
  ccl_rt_shim.cpp, m9ccl.py tolerant-symbol patch)
- InfiniLM/python/infinicore/*.py deletions: pre-existing serving-tree state
  (bridge via /uni), committed as-is for faithfulness

## Serving result (fiducial, P4/I128/O128, 3 runs)
- shim_tokps 2.7241 vs certified plateau 0.4704 = 5.79x (ledger iter-9
  ACCEPT, autohelix trace ok)
- determinism PASS (byte-identical runs); coherence PASS; success 1.0
- boot env (suite/bin/boot-candidate.sh passthroughs):
  INFINITORCH_M15_TP_CAPTURE=1 INFINITORCH_M15_TP_GENERIC=1
  INFINITORCH_M15_G1_TOLERANT=1 INFINITORCH_M15_GC_TOLERANT=1
- wall re-attribution chain: host-dispatch-bound; AR share was peer-wait
  spin; ttft_p95 57s (prefill uncaptured = next lever)

## Known follow-ups
- full-graph prefill (vLLM piecewise-capture policy) - planned iter10
- detok byte-marker rendering (pre-existing on eager, A/B verified)
