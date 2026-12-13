
---

# M6 RESULT — hardening + Gate D′ (2026-12-08, tj-112)

Evidence: `README-M6.md` · artifacts `postfix/teardown_{1..20}.json`,
`teardown_x20_summary.txt`, `g_m4_dprime64.json`, `postfix/gate_a_entry.json` ·
logs `logs/chain_m6_dp64.log`, `g_m4_dprime64.log`,
`postfix/gate_a_entry4.log`, `postfix/teardown_x20.log`.

| Gate | Verdict | Numbers |
|---|---|---|
| G-M6-1 teardown ×20 | PASS with F-3 recorded | verdict-PASS **20/20**; exit-0 14/20 — the 6 non-zero exits are the F-3 teardown hang (`hc_memory bad ptr` at exit), vendor-gated to M4-6 |
| G-M6-2 Gate D′ | **PASS** | 100 % tier-① captured decode (224/224 READY, alloc-free); replay **116.3 ms/tok vs eager 307.6 = 2.65×** (target ≥1.5× ✓) on real 32B, 56L, bf16, 64 new tokens; greedy bitwise == eager through step 13, then the recorded step-15 bf16 near-tie (top-2 gap 0.125, F-M5a-2 class) forks the trajectories |
| Gate A (resumed) | **PASS** | plan-bind + 619-tensor load + static-KV generation; first full parity stage vs native HF transformers: **argmax-eq 1.0000, KL 2.463e-03 ≤ 2.5e-3**, greedy prefix full. Required fixes: missing import; parity reference on second card (`HF_DEV`/`CUDA_VISIBLE_DEVICES` — F-M5a-3 class memory constraint) |

Rollback base: `snapshots/shim-v3-m4.manifest.md5.postfix` (post-fix tree).
Open vendor-gated items (blockers for the strict forms only): F-3 teardown
exit hang/double-free (M4-6); F-6 hybrid-band attribution; module-GEMM
call-order dependence (probes G/I, tracked separately).
