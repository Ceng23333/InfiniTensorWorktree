# STATUS — M2: minicpm5 serve-surface classification + NI TODO list locked — 2026-12-14

Plan: PLAN-C610-minicpm5-shim-campaign-20261214.md (M2) · base: refined
deliverable bs1-submod + c610-port series v2 (rebased this session; port
revalidated: surface PASS + Recipe A TP4 184.9759 ms/tok = pre-rebase 184.96).

**M2 EXIT ✓** — the fail-closed serve-surface gate classifies the resharded
MiniCPM5-16A3 checkpoint on the refined stack and produces the M3 TODO list,
live-boot verified.

## 1. Decline classification (CPU-only) — PASS

```
SERVE_SURFACE_DECLINE model_type=minicpm5_moe ckpt_keys=13269 dense_params=311
  unmapped=13095 -> 3 kernels/features not implemented:
  moe.experts/grouped_gemm       hits=12960   (27 MoE layers x 160 experts x gate/up/down)
  moe.dispatch/token_expert_scatter_gather hits=108
  moe.router/softmax_topk_route  hits=27
```

Ledger rows land (`m2_ni_todo.json` archived). The existing key-regexes
handled minicpm5 naming with ZERO gate changes.

**Classification nuance (recorded)**: the 108 dispatch hits are the 27
**shared-expert** MLP key groups (`mlp.shared_experts.*`) — the shared
expert is a DENSE MLP that the M3 vendored model serves through the proven
dense ruleset (no scatter needed). The true routed-token dispatch
(sort + segment + weighted combine) is implemented inside M3's experts
class. The vendored model.py therefore absorbs the dispatch hits without
a separate kernel.

## 2. Live boot decline — PASS (fail-closed, zero card memory)

`--model /models/minicpm5.16a3.v0314-st --tp 2 --model-backend shim` boot →
`ShimNotImplemented [serve/model_type=minicpm5_moe]` (logged twice: gate +
structured raise), container exit 3, **dlsmi baseline 289 MiB on all cards**
(0 MiB held for the process life — the Recipe C contract, on the refined
stack). Log archived: `m2_boot.log`.

## 3. Vendoring note (M2→M3 split, recorded)

The gate fires BEFORE any model import, so the vendored
`vllm_minicpm5_model_v3.py` executes only in M3. M2's deliverables are the
classification + TODO lock; the vendored file (M8 flip of
`vendored_vllm/minicpm5_vllm_orig.py`, 740 lines, pristine extracted from
the image's `/opt/vllm_minicpm5/vllm_minicpm5/model.py`) is M3's first
artifact. Binding work needed in M3 (recorded): `bind_vendored_model()`
hard-imports `vllm_qwen3_model_v3` — M3 adds a model_type dispatch
(qwen3 | minicpm5_moe) + shim_engine `model_type` from hf_config
(two hardcoded "qwen3" sites).

## 4. M3 TODO (the work breakdown, from the ledger + this analysis)

1. `moe.router/softmax_topk_route` (27): fp32 sigmoid + e_score_correction
   bias → top-16 → normalize → ×3.66 scaling in-router (HF parity per
   minicpm5 modeling code).
2. `moe.experts/grouped_gemm` + routed dispatch (27): token→expert index
   sort + segment boundaries + per-expert bridge loop (gate/up/down 512) +
   `index_add_` weighted combine — correctness-first; fused kernel = perf
   follow-up.
3. shared expert (108 keys): dense MLP via the existing ruleset.
4. Vendored `vllm_minicpm5_model_v3.py`: gated attention (per-head [q|gate]
   packing, fp32 sigmoid) + dense layer 0 + norms/embed — dense parts ride
   the qwen3-proven ruleset patterns.
5. Parity rig vs the checkpoint's own HF eager (`modeling_minicpm.py`,
   trust-remote-code) on CPU; then gate pass → TP2 boot gates → probe.

Artifacts: `artifacts/c610/minicpm5/` — `m2_ni_todo.json`, `m2_boot.log`,
`m1_vllm_extract.txt`, `minicpm5_vllm_orig.py` (in refined/repo/vendored_vllm).
