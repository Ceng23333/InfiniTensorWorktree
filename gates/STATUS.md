# STATUS 鈥?Qwen3-30B Mars adapting on tj-189 (handoff 2026-12-03 20:38:54)

## Headline
- **P4 MET**: Mooncake gate (148 reqs, 16k) **ratio 0.835** (>= 0.50) 鈥?InfiniLM TP4 graph mode 171.9 out-tok/s vs re-locked vLLM 0.30 TP4 205.7.
  Trajectory: 0.281 (metax-9 eager) -> 0.425 (tj-189 eager) -> **0.835 (tj-189 graph)**.
- **Root cause of the graph-replay blocker found and fixed** (commit 27a3a17 (frozen series; was c98bd21 before the freeze rewrite)): ATen temporaries inside captured Mars ops
  (hcop MoE `result`, paged_caching staging) were recycled after capture and the MoE copy-back was an unrecorded blocking
  cudaMemcpy -> hollow decode graph. Fix: `adaptor::retain_for_graph()` + async aligned copy. Determinism 3/3 b1 golden, b8 8/8,
  both AR backends. Lever 3 (P2P custom AR) NOT needed; lever 1b negative (HCCL stays on socket transport; irrelevant now).
- Build: f501597 gates(tj-189): R1-R5 tooling, golden reference, gate. Standing state: candidate **graph mode** (GPUs 4-7 :8300, --enable-graph,
  COMPILE_MAX_SEQ=1024, torch_async GEMM, torch AR, 16k, MAXB 32) + re-locked vLLM 0.30 baseline (GPUs 0-3 :8400).
- Remaining gap: eager prefill (P8-mixed cell 0.13; in-tok/s 5586 vs 6753). Next lever = prefill (piecewise/compile, scheduler).
- Known: F13 platform-wide batched long-prefill near-tie noise (both engines; graph replay removes it at fixed batch).
- Artifacts: gates/artifacts/{r4-eager-180300, r4-graph-202337, mooncake-gate-20261203, campaign-20261203, baseline-lock-20261203-tj189.txt};
  golden: gates/golden/tp1-static.txt. Facts mirror: /private/zenghua/facts/. Workspace: Qw3-mars-adapting (Windows).

## 2026-12-04 - FROZEN + PUBLISHED
- Frozen tip 0db0991 = tag v2026.12.03-infinilm-qwen30b-tp4-graph-tj189-0.835 (clean 4-commit rewrite of the tip; backup/pre-freeze-20261204 = 93081f9).
- Published: github.com/Ceng23333/InfiniTensorWorktree branch adapt/qwen3-30b-mars-tj189-graph-0.835 (+ tags). See FREEZE-0.835.md.
- 235B next: SURVEY-235B-paths.md (Path 1 PP2xTP4 BF16 first for correctness; Path 2 experts-W8A8 for the full gate).

## 2026-12-04 - 235B int8 checkpoint + vLLM int8 baseline (quant gate PASS)
- `/private/zenghua/Qwen_Qwen3-235B-A22B-Instruct-2507-int8/` (243 GB, RTN per-channel int8 experts, compressed-tensors W8A8), quantized on the pod in 18 min.
- vLLM 0.30 TP8 int8: full 148-req Mooncake window @16k 176.9 out-tok/s (= Path-2 denominator); A/B on the 8k window vs BF16: 1.012x, TTFT p50 0.79 s vs 4.83 s; greedy 7/10 identical.
- See QUANT-235B-REPORT.md and SURVEY-235B-paths.md. Standing state unchanged (30B graph candidate + baseline).

## 2026-12-04 22:10 - int8 235B adaptation day 1-3 (takeover-6)
- W1-W3 done and validated (commits 3099627, 7005a6e, 38bb50a, 1aeae2d + W4): InfiniLM serves the int8 235B correctly.
- IG1 PASS (vs vLLM int8 ref: sim 0.863, 0 garbage; vs BF16: 0.874), IG2 PASS (3/3 x 8/8 identical, eager TP8).
- IG3 eager = 14.17 out-tok/s (ratio 0.080 vs 176.9): eager decode ~1 s/step is CPU-launch-bound; graph mode is mandatory.
- Graph mode at TP8 is BLOCKED by a MetaX/HCCL defect: world-8 HCCL collectives initialized inside a process that already
  hosts comms SIGBUS (libhccl), eager + captured, fd-limit independent; process-per-rank world 8 PASSES (repro pair in
  38bb50a/1aeae2d messages). PP2xTP4 hits the same wall at global-comm init (both AR backends; W4 allowlist patch added).
- Paths: lever 3 (P2P custom AR at TP8, InfiniCCL init comms proven OK in m2) or MetaX escalation with the repro pair.
- Standing state restored and healthy after every 235B run (smoke golden both servers).
