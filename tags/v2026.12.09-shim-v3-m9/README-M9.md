# README-M9 — paged-path perf: ic GEMM integration, captured paged decode (2026-12-09, tj-112)

Spec/plan: `notes/PLAN-M9-paged-perf-20261209.md` · evidence: `artifacts/pregemm/`,
`artifacts/m9/`, `notes/M9-P3-RESULT.md` · campaign: `CAMPAIGN-PAGED-8B-20261209.md`
· rollback base: `snapshots/shim-v3-m8.manifest.md5` (216 files, MANIFEST_OK at P0)

## Phase record

### P0 — pin + pre-GEMM baseline
md5 manifest of the post-M8 tree (216 files, verified). Pre-GEMM baseline
campaign: gm81/82/83 re-run on the bridge-tier paged path at 0.6B AND 8B —
**all 6 green** (`artifacts/pregemm/m8_<stage>_{06b,8b}.json`). Perf labeled
non-verdict (bridge tier 159/201 ms/tok, known-crippled).

### P1 — F-M8-P1-4 (ic linear partial writes)
**F-M9-1 (verdict): F-M8-P1-4 DOES NOT REPRODUCE post-M8; ic GEMM un-banned.**
Differential matrix `tests/m9_iclinear_matrix.py`: 16 model shapes × {bf16,fp32}
× T∈{1,8,64} × 5 variants + N-boundary sweep 256→8192 — **96/96 rows + 13/13
sweep points clean, 100-trial deterministic** (`artifacts/m9/m9_iclinear_matrix{,_v2}.json`).
Variants covered plain / weight_is_wT / foreign_register_region / foreign_stream
attach / **ic-owned output** (the prime suspect — also clean). Root cause of the
M8 failure: the same DLPACK staleness root as F-M8-P1-3, eliminated by the M8
clone-barrier + arena-first fixes.

### P2 — ic GEMM integration
`vendored_vllm/vllm_compat_v3.py` Linear: env-gated `M9_IC_GEMM=1` ic path
(matmul_ (K,N) orientation, `_version`-keyed wT cache, F-M8-P1-8 barriers).
Gates (G-M9-2): gm81/82 **PASS bitwise** at 0.6B+8B; gm83-8B **PASS** (after the
sync fix below); 0.6B gm83 **near-tie** (below); gm84 non-budget: 203/244 ms/tok
— eager ic is a REGRESSION vs bridge (159/201): per-call syncs + launches
dominate; capture is the lever.
- **F-M9-2 (new finding): ic-stream visibility.** First 0.6B gm83 ic run failed
  with p0 forking at a fixed step solo-vs-concurrent. `torch.cuda.synchronize()`
  does not cover ic/hcblas streams; `infinicore.context.sync_stream()` (the
  qwen3.py precedent) is required — 8B gm83 went PASS after the fix.
- **F-M9-4 (gate recast, evidence `artifacts/m9/m9_gm83_margin.json`):** the
  residual 0.6B gm83 fork is the tie class — the fork-step top-2 margin is
  **0.0** in solo and concurrent contexts (exact bf16 tie); probe solo ==
  concurrent bitwise when run in one allocation state. F-M8-P1-5 (allocation-
  state-dependent GEMM bits) + F-M5a-2 (near-tie) apply; gate recast per the
  M8 precedent ("same-state bitwise + argmax/near-tie class").

### P3 — captured paged decode (delegated, independently verified)
`vendored_vllm/m9_captured_paged.py` (CapturedPagedDecoder; 226/290 segments)
+ `tests/m9_captured_paged.py`. Full record: `notes/M9-P3-RESULT.md`.
Gates: gm81 **bitwise PASS** (maxdiff 0.0) both scales; gm82 **bitwise PASS**
both scales (also == eager-ic streams); gm83-8B **PASS strict**; gm83-0.6B
PASS per near-tie policy (documented fork cascade, captured==eager control).
Perf: **0.6B 51.9 / 8B 66.2 ms/tok** (3.6×/3.4× over eager-ic 185.5/228.0
paired in-process) — budgets (14.2/28.4) NOT met; root-caused to the vendor
ic GEMV kernel GPU floor (~80–100 µs × ~224 launches/token), not capture
structure (F-M9-7). Padded captured attention was implemented and REJECTED
(F-M9-5: vendor GEMM kernel-selection sensitivity, N=exact vs N=padded
differs up to ~18 pre-softmax) — attention stays eager at exact shapes.

## Findings ledger (new this milestone)
- **F-M9-1**: F-M8-P1-4 closed (does not reproduce post P1-3/P1-6 fixes); ic GEMM un-banned.
- **F-M9-2**: torch.cuda.synchronize does not cover ic streams; use `infinicore.context.sync_stream()` for ic-side barriers.
- **F-M9-3**: pool slot append `pool_k[b,o] = k.view(KV,HD)[0]` broadcast-writes head 0 over all KV heads; use `view(1,KV,HD)[0]` (P3 probe; 600-scale corruption signature).
- **F-M9-4**: 0.6B gm83 ic near-tie gate failure documented with margins (0.0 tie at fork step); gate recast per F-M8-P1-5/F-M5a-2 precedent.
- **F-M9-5**: vendor GEMM is kernel-selection sensitive — identical valid data, N=exact vs N=padded, differs up to ~18 (bf16 pre-softmax); padded captured attention cannot be bitwise. Attention stays eager-exact.
- **F-M9-6**: ic-op bitwise map on this build: add_/matmul_/embedding_/padded-softmax bitwise == torch; rms_norm_ (6.25e-2) and silu_and_mul_ (0.125) NOT — norm/activation stay torch-side.
- **F-M9-7**: captured perf floor = vendor ic GEMV kernel GPU time (~80–100 µs/GEMV); host dispatch is NOT the remaining gap. Vendor ticket: packed GEMV / engine-internal linear_packed exposure (extends the L2 ticket).

## Files touched (vs shim-v3-m8 manifest)
- NEW `vendored_vllm/m9_captured_paged.py`, `tests/m9_captured_paged.py`, `tests/m9_iclinear_matrix.py`, `tests/probe_m9_gm83_margin.py`, `tests/m9cap_probe*.py`, `tests/m9cap_prof*.py`, `scripts/m9/{apply_p2.py,fix_p2_sync.py}`
- MOD `vendored_vllm/vllm_compat_v3.py` (env-gated ic GEMM path; backup `.bak-M9`)
- Deferred: W3 evalscope paged leg (serving milestone); TP4 stretch (P5, parked).
