# M6 evidence log — hardening + Gate D′ (2026-12-08, tj-112)

## G-M6-1 — teardown ×20 (exit-0 hardening)
`tests/chain_m6_dp64.sh` loop over `g_m4_replay_decode.py` (8L quick config,
infiniops). Results: **verdict-PASS 20/20**; exit-0 **14/20**; the 6 non-zero
exits are the F-3 teardown hang class (post-verdict exit hang / `hc_memory
bad ptr` noise; runs with `-k` KILL-follows-TERM). Per-run JSONs:
`artifacts/postfix/teardown_{1..20}.json` (all PASS), summary
`artifacts/postfix/teardown_x20_summary.txt`, per-run logs
`logs/postfix/teardown_*.log`, chain log `logs/chain_m6_dp64.log`.
**F-3 (teardown exit hang/double-free) remains the vendor-gated open item
against the strict exit-0 criterion — gated to M4-6 as before.**

## G-M6-2 — Gate D′ (100 % tier-① decode + replay ≥1.5× eager)
56L real Qwen3-32B, bf16, single card, 64 new tokens:
`artifacts/g_m4_dprime64.json`, `logs/g_m4_dprime64.log`.
- 100 % tier-① decode: full captured path (224/224 segments READY),
  alloc-free replay (ic_alloc_delta 0).
- Replay **116.3 ms/tok vs eager 307.6 ms/tok = 2.65×** (target ≥1.5× ✓).
- Correctness: bitwise-identical greedy through step 13; divergence at the
  step-15 bf16 near-tie (top-2 gap 0.125, probe `g_m4_probeP_margins.log`)
  forking the trajectories — F-M5a-2 noise class, not a correctness defect.
  Teacher-forced parity criteria (argmax-eq + KL, Gate-C′ lineage) are covered
  by Gate-A: **argmax-eq 1.0000, KL 2.463e-03 ≤ 2.5e-3** (`logs/postfix/
  gate_a_entry4.log`, `artifacts/postfix/gate_a_entry.json`).

## Gate A (resumed per direction after M4 closure)
`tests/gate_a_entry_v3.py` — plan-bind (sha256 identity), 619-tensor stream
load, static-KV greedy generation, and for the first time the **completed
parity stage vs native HF transformers**: argmax-eq 1.0, KL 2.463e-03,
greedy common prefix full. Fixes needed to get here: missing
`AutoModelForCausalLM` import; parity reference moved to a second card
(`HF_DEV=cuda:1` + `CUDA_VISIBLE_DEVICES=1,2` — shim + native HF cannot share
one 63.59 GiB card, F-M5a-3 class). Backups `*.bak-import`, `*.bak-hfdev`.
Evidence: `logs/postfix/gate_a_entry{,2,3,4}.log`.

## Verdict
G-M6-1: PASS with F-3 recorded as the vendor-gated blocker for strict
exit-0 (20/20 functional PASS). G-M6-2 (Gate D′): **PASS (2.65× ≥ 1.5×,
alloc-free, tier-① complete)**. Gate A: **PASS**.
