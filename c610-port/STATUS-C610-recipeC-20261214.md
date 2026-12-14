# STATUS — Recipe C (serve-surface) on C610, Qwen3-8B — 2026-12-14

**Result: `SERVE_SURFACE_CHECK_PASS`** — CPU-only, no cards touched
(GPUs 0/1 tenanted throughout, untouched). Quickstart Recipe C mechanics
reproduced on the C610 port with **Qwen3-8B precisely** as the subject:
the dense-surface positive gate returns `[]` (boot would proceed), and the
decline machinery fires correctly on an unimplemented surface.

## Stack provenance (see PLAN §0/§1)

- Freeze `54c9ea48` (tag `v2026.12.14-shim-v3-m15b-clean-freeze`):
  tracked tarball sha256 `c5c063ae…` ✓ (PC + C610), infinitorch + vendored_vllm.
- Vendored IL from git tree `62db3a86` (= MANIFEST IL_TREE), archive sha256
  `568fe77b…` ✓ (PC + C610).
- Native: C610 qy build `_infinicore.cpython-312.so` + `libinfinicore_runtime.so`
  (unified-20261117 build root, Dec-11) — grafted (P3).
- `infinicore` python wrapper: unified-20261117 (P2 — freeze wrapper set
  aside as `infinicore.mars-era-src`: it requires `_infinicore.Device.Type.MARS`,
  absent from the qy build; **this failure was hit live and is the honest
  port boundary found by this startup proof**).
- Container `dl-vllm-minicpm5-16a3-qy:v2026.09.21`, py3.12, CPU-only
  (no dlrt runtime, no DL_DEVICES).

## Output (verbatim, trimmed)

```
vllm_compat_il from: /fx/tree/vendored_vllm/vllm_compat_il.py
infinitorch from: /fx/tree/infinitorch/__init__.py
dense-8B decline list: []
single-file minicpm5 decline list: []   (contract: no index -> no classification)
SERVE_SURFACE_DECLINE model_type=qwen3_moe ckpt_keys=75 dense_params=25 unmapped=50 -> 2 kernels/features not implemented:
  moe.experts/grouped_gemm  hits=48  hint=bridge loop per expert (correctness-first); grouped-GEMM kernel is the perf follow-up
  moe.router/softmax_topk_route  hits=2  hint=index-sort + segment boundaries on the bridge (correctness-first); fused router kernel later
synthetic MoE raised: ShimNotImplemented: [serve/model_type=qwen3_moe] 2 kernels/features not implemented (50 checkpoint keys unmapped) detail=/fx/synthetic-moe-idx
  ledger: moe.experts/grouped_gemm hits=1 …
  ledger: moe.router/softmax_topk_route hits=1 …
SERVE_SURFACE_CHECK_PASS
```

## Reading

- **Recipe C on Qwen3-8B precisely**: `dense-8B decline list: []` — the
  gate classifies every Qwen3-8B checkpoint key as implemented on the
  ported stack; a real serve boot would proceed unchanged. This is the
  C610 analog of tj-112's `SERVE_SURFACE_CHECK_PASS` dense-8B leg.
- Negative path (synthetic qwen3_moe index — C610 has no sharded MoE ckpt;
  single-file minicpm5 no-ops **by contract**): same class taxonomy as the
  tj-112 30B record (grouped_gemm / router), structured raise + NI ledger.
- Meaning for A/B: the ported stack imports (infinitorch + vendored face +
  IL server package + qy infinicore) and the seam gate works on qy. What is
  NOT yet proven: device init, G-A/G-B/G-C capture gates, serve paths —
  that is Recipes A/B (PLAN-C610-recipeAB-20261214.md).

Artifacts on C610: `/home/admin01/workspace_c610/shim-freeze-20261214/`
(`tree/`, `recipeC_surface_check.py`, `runner-recipeC.sh`,
`synthetic-moe-idx/`). Local PC mirror:
`deepseek-harness/C610/qwen3-8b-shim-port/`.
tj-112 note: the aborted first Recipe A launch there was killed; tj-112
verified clean (8 cards Available) before this C610 work started.
