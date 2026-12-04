# FREEZE - Qwen3-30B-A3B TP4 graph mode on tj-189, Mooncake gate ratio 0.835 (result 2026-12-03, frozen 2026-12-04)

## Lineage
- Wrapper: InfiniTensorWorktree snapshot import of tag v2026.11.25-infinilm-policy-freeze (root commit 3741da3; remote main = 1568ca4 - a snapshot import, so no shared git ancestry).
- Pins (MANIFEST): IL_SHA=3970b94aaf8220fdf9e7ceb415800c5007ac7a41 (Ceng23333/InfiniLM), IC_SHA=f9c11542a0dc77aa32445e827d78c729b2f63356 (Ceng23333/InfiniCore), ITW_SHA=9e2fc6588b93ea284ca378fd4c27502faf5959b8, PIN_DATE=2026-11-25.
- 23 commits: 949434c (lead: 235B skip-load forward + Mars bridge set) -> replayed campaign series (A' Triton MoE runner, GIL/graph/allocator/blocktable fixes, torch_async GEMM, torch ProcessGroupNCCL AR hook, A/B knobs) -> tj-189 gates -> async paged staging -> retain-for-graph fix (the root-cause fix) -> this freeze.
- Published as branch `adapt/qwen3-30b-mars-tj189-graph-0.835` + tag `v2026.12.03-infinilm-qwen30b-tp4-graph-tj189-0.835` on github.com/Ceng23333/InfiniTensorWorktree.

## Environment (tj-189 pod dev-zhangbolun-infiniorch202611261545-plnb-pod-0)
- 8x Mars X203 64 GB, driver 3.6.11, hpcc 3.9.0.31, HCCL 2.30.4, x86_64, no docker.
- torch 2.10.0+mars3.9.0.8, triton 3.6.0+mars3.9.0.8, vllm 0.30.0, vllm_mars 0.30.0+g4d74c1.d20261026.hpcc3.9.0.100.torch2.10.0, hcoplib 0.4.15+g369cd71.hpcc3.9.0.31.torch2.10, transformers 5.20.2, python 3.10.10.
- Build: xmake v3.1.2 (/private/zenghua/projects/qwen3-235b-infinilm/xmake-bundle, needs /opt/conda/lib for ncurses), INFINILM_MARS_OPTIMIZE=O0, INFINI_ROOT=build/prefix (lineage prebuilt libinfinirt/infiniops/infiniccl). Rebuild: gates/rebuild_infinilm.sh (~2 min).
- Model: /private/zenghua/Qwen3-30B-A3B-Instruct-2507 (57 GB BF16, config sha a1ee086a).

## Result
- Mooncake gate (148 reqs, minute-10 peak, 16k ctx, gates/traces/mooncake_gate_p10_120s_s5.jsonl): InfiniLM TP4 graph 171.9 out-tok/s, 5586 in-tok/s, TTFT p50 1.11 s vs vLLM 0.30 TP4 205.7 out-tok/s, 6753 in-tok/s, TTFT p50 0.64 s -> ratio 0.835 (>= 0.50 MET). Eager: 0.425. metax-9 (vllm 0.20): 0.281.
- Campaign: seq32s 0.694, seq32 0.694, P32 0.662 (1378 vs 2081 tok/s), P8-mixed 0.129 (prefill-bound).
- Determinism: graph b1 3/3 golden (byte-identical to gates/golden/tp1-static.txt), b8 8/8 identical, both AR backends, 0 traps.

## Reproduce
    source gates/gate_env.sh
    bash gates/serve_vllm_tp4_locked.sh                 # baseline, GPUs 0-3 :8400 (shm shim inside)
    AR=torch INFINILM_MARS_GEMM_BACKEND=torch_async CACHELEN=16384 NBLOCKS=1024 MAXNEW=2048 MAXB=32       INFINILM_EXTRA_ARGS="--enable-graph" INFINI_COMPILE_MAX_SEQ=1024 bash gates/serve_infinilm_tp4.sh   # GPUs 4-7 :8300
    bash gates/mooncake_gate_compare.sh                 # PASS = 0 errors both + 0 traps + alive + 8x short identical
    AR=torch bash gates/tp4_graph_one.sh 1              # harness: full decode graph golden
Rules: never kill a process during weight load / context creation (mars queue-block ioctl is uninterruptible); HPCC_HOME must be exported; fixed store ports.

## Known
- F13: batched long-prefill greedy near-tie noise on this platform for BOTH engines (graph replay removes it at fixed batch).
- Remaining gap: eager prefill (~700 op dispatches per 6k-token step).
