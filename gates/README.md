# tj-189 gate tools (host-direct, no docker)

Worktree `/root/zenghua/qwen3-transfer/worktree` (`$T`), tools in `$T/gates/` (`$G`), logs in `$G/logs/` (`$L`).
Every script sources `gate_env.sh` (HPCC_HOME is mandatory for vllm_mars 0.30). GPUs: candidate InfiniLM 4-7 :8300, baseline vLLM 0-3 :8400.
Canonical worktree version of this directory = `gates/` on tj-189; the workspace mirror is `scripts/remote/tj189/`.

| Script | Purpose |
|---|---|
| `gate_env.sh` | runtime env (loader path, PYTHONPATH, HPCC_HOME/CUDA_HOME/HCCL_HOME, MODEL, caches, aiperf, tokenizer) |
| `run_gate.sh <tp1-static\|tp4-paged-b1\|tp4-paged-b8>` | real-weights golden gates; env EXTRA, TAG; prints rc/responses/anchors/traps/total_time |
| `tp4_graph_one.sh <1\|8>` | one graph-mode harness run (torch_async + FA in-graph; `AR` selects the all-reduce backend, default torch) |
| `serve_infinilm_tp4.sh` / `stop_candidate.sh` | candidate server (setsid) / stop (SIGTERM, waits; `FORCE=1` only if not in ctx creation) |
| `serve_vllm_tp4_locked.sh` / `stop_baseline.sh` / `write_baseline_lock.sh` | re-locked vLLM 0.30 TP4 baseline on GPUs 0-3 |
| `ccl_bench_fixedport.py`, `t6_hccl_transport_matrix.sh` | lever 1b: HCCL transport matrix (env-only, HCCL_DEBUG=INFO) |
| `t6_hccl_graph_repro.py`, `t6_run_repro.sh` | lever 1a: HCCL-in-graph replay repro (proc_torch / thread_tg / thread_raw / thread_raw_tl) |
| `patch_aiperf_tj189.sh`, `aiperf_selftest.sh`, `mooncake_gate.sh`, `gate_metrics.py`, `mooncake_gate_compare.sh` | Mooncake gate (148-req window vs the re-locked baseline) |
| `soak_client.py`, `soak_tp4.sh`, `burst_fixed.py`, `bench_seq.py`, `campaign.sh`, `campaign_report.py` | soak / P32 / seq / campaign cells |
| `amplified_prompt.txt` | ~600-token deterministic prompt for b8 / golden probes / seq32 |
| `traces/` | Mooncake gate window + smoke (from the workspace) |
