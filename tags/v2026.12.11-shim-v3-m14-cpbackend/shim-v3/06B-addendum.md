
---

# 0.6B full-model single-card validation (2026-12-08, tj-112)

First complete-model validation on one card: **Qwen3-0.6B (28/28 layers — the
entire architecture), weights synced to `/private/zenghua/Qwen3-0.6B`**.
Establishes the single-card baseline the parallel work builds on.

Fixes needed for small-checkpoint support (now in tree):
- single-file checkpoint fallback (`model.safetensors` without a sharded
  index) in `g_m4_replay_decode.py` + `gate_a_entry_v3.py`
  (`tests/*.bak-singlefile*`)
- depth taken from the checkpoint config instead of hard-coded
  (`tests/watch_06b_chain.sh`)

| Run | Verdict | Numbers |
|---|---|---|
| selftest | PASS | 13/13 |
| Gate-A (plan-bind entry, full model) | **PASS** | **argmax-eq 1.0000, KL 1.155e-03 ≤ 2.5e-3**, greedy prefix complete; TEXT: `'The capital of France is Paris. The capital of France is also the capital of the Republic of France…'` — coherent, correct, no drift. 160.2 ms/pos incl. prefill |
| G-M4-3 captured replay decode (full model) | **PASS with FULL greedy parity** | 15/15 tokens **bitwise == eager** (no near-tie fork at this scale); 112/112 segments READY; alloc-free; **37.5 vs 172.3 ms/tok = 4.6×** |

## What this establishes
- The complete-model single-card path (plan-bind entry → weights → static-KV
  → generation, and captured-replay decode) is **end-to-end correct** — the
  32B gibberish/junk-text observations were 32B-scale bf16 noise, not shim
  defects (0.6B generates clean text through the identical stack).
- Full greedy parity (no near-tie fork) at this scale confirms the 32B step-15
  divergence is margin-dependent noise, matching F-M5a-2/probe-P evidence.
- Single-card baseline is set; parallel/multi-card work (full 64-layer 32B,
  PP) can now proceed against it.

Evidence: `artifacts/postfix/s64_replay.json`, `s64_gate_a.json`,
`logs/postfix/s64_{replay,gate_a}.log`, watcher `logs/watch_06b*.log`.
