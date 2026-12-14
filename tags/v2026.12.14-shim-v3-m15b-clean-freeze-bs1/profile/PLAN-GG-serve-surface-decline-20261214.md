# PLAN — serve-surface decline: the productive entry outputs the
# not-implemented kernel/feature list BEFORE weight loading
# 2026-12-14 +08 · host tj-112 · tree shim-v3 · parent: Recipe C of
# notes/QUICKSTART-shimming-generic-20261214.md (the Qwen3-MoE 30B exception)
# EXECUTION WINDOW: strictly AFTER GG_LADDER_ALL_DONE — the ladder's observe
# cells import this tree fresh per cell; a mid-run edit to shim_engine.py /
# vllm_compat_il.py would leak into remaining cells. Implementation = one
# session; validation rides the post-ladder wrap-up.

## 1. What changes (measured, not hypothetical)

Today (`gg_moe_serve_exception.py` output, 2026-12-14): pointing the
productive entry at Qwen3-MoE 30B builds the DENSE ruleset model and dies at
the weight load with `RuntimeError: unmapped checkpoint keys (18480): [… raw
tensor names]` — the operator gets raw tensor names, not the kernel/feature
answer, and ~30 s of shard reads are spent before the failure. The fix moves
the answer BEFORE weight loading: a serve-surface check that classifies the
checkpoint against the implemented surface and FAILS with the structured
list of not-implemented kernels/features.

## 2. Design (the M12 contract applied at serve-boot time)

- **Classification, cheap first**: read `model.safetensors.index.json` +
  `config.json` (CPU-only, no tensor reads — the index is a few hundred KB)
  and classify every checkpoint key against the dense ruleset parameter set.
  Mapped ⇒ implemented; unmapped ⇒ classify into a kernel/feature class by a
  small pattern table (the M12 OPS_MAP precedent: key-class →
  surface/op/reason/hint).
- **The table for this class of model** (seeded from the recorded M12
  summary — `artifacts/m12/m12_moe_ni_gate_20261211/ni_summary.json` — and
  tonight's classifier output):

  | checkpoint key class | surface/op | reason | hint |
  |---|---|---|---|
  | `mlp.gate.weight` | `moe.router/softmax_topk_route` | router has no implemented path (softmax→top-k→renorm) | index-sort + segment boundaries on the bridge; fused kernel later |
  | `mlp.experts.N.{gate,up,down}_proj.weight` | `moe.experts/grouped_gemm` | 128 expert GEMMs, no grouped-GEMM path | correctness-first: bridge loop per expert; grouped GEMM kernel is the perf follow-up |
  | `mlp.experts.N.*` dispatch/combine | `moe.dispatch/token_expert_scatter_gather` + `weighted_combine` | token→expert grouping and weighted combine unimplemented | bridge index_add_ first; fused later |

  (48 layers × 128 experts ⇒ the classifier reports `moe.experts/grouped_gemm:
  18432`, `moe.router/softmax_topk_route: 48` — tonight's measured numbers.)
- **Structured signal, not a new one**: the decline goes through
  `infinitorch.ni` — `ni.record(surface, op, kind="feature", reason, hint)`
  per class (so `INFINITORCH_NI_LEDGER` gets rows, deduped by summarize),
  then ONE fail-closed raise:
  `ShimNotImplemented("serve", f"model_type={model_type}", reason="N kernels/features not implemented", hint="[the deduped list]", detail="key classes: …")`.
  Silent-dense-interpretation is NOT an outcome (the v0 sin rule).
- **Output shape on the serve log** (what the operator sees instead of raw
  tensor names):

  ```text
  SERVE_SURFACE_DECLINE model_type=qwen3_moe ckpt_keys=18867 dense_params=531
    unmapped=18480 → 3 kernels/features not implemented:
    moe.experts/grouped_gemm            hits=18432
    moe.router/softmax_topk_route       hits=48
    moe.dispatch/token_expert_scatter_gather (+weighted_combine)  hits=…
  # provenance: per-class rows recorded to the NI ledger (Recipe C)
  ShimNotImplemented: [serve/model_type=qwen3_moe] … hint=[the list]
  ```

## 3. Work items

| # | item | exact anchor |
|---|---|---|
| W1 | `serve_surface_decline(hf_cfg, model_dir) -> list[dict]` in `vendored_vllm/vllm_compat_il.py` (the seam-owned module): index+config classifier (tonight's `tests/gg_moe_serve_exception.py` logic, promoted), class table above, `ni.record` per class, returns the deduped class list | new fn next to `load_tp_weights` (vllm_compat_il.py:534) |
| W2 | insertion, fail-closed BEFORE weight load, at BOTH boot sites: TP4 worker init (shim_engine.py:~138, before `load_tp_weights`) and TP1 seam init (shim_engine.py:~975, before `m8.load_model_weights`): call, and on non-empty list print the SERVE_SURFACE_DECLINE block + `raise ShimNotImplemented("serve", …, hint=[list])` | shim_engine.py:138 / :975 |
| W3 | dense fast path: every key mapped ⇒ return [] — zero behavior change for 8B (the index read is the only cost, ~ms) | W1 |
| W4 | CPU-only unit test: promote `tests/gg_moe_serve_exception.py` into `tests/gg_serve_surface_check.py` — asserts the MoE classification (3 classes, 18480) AND the dense 8B classification (empty) against the on-host configs/indexes; runs during measured phases | tests/ |
| W5 | ladder-driver integration (the deferred half of the earlier NI wiring): `gg_ladder_observe.sh` exports `INFINITORCH_NI_LEDGER` + prints `diag_ni_rows` — lands in the same window, also post-ladder | tests/gg_ladder_observe.sh |
| W6 | docs: Recipe C's exception block gains the SERVE_SURFACE_DECLINE transcript (real, from G-B validation) replacing the raw RuntimeError block | notes/QUICKSTART-shimming-generic-20261214.md |

## 4. Gates (order)

| stage | what | PASS |
|---|---|---|
| G-A dense unaffected | one Recipe A observe on 8B | rc 0, sanity green, NO SERVE_SURFACE_DECLINE lines, `diag_ni_rows=0` |
| G-B MoE boot | the Recipe C command against Qwen3-MoE 30B | boot fails BEFORE weight load (no safetensors tensor-read lines in the log); SERVE_SURFACE_DECLINE block lists the 3 classes with tonight's exact counts; ShimNotImplemented raised; ledger rows present (deduped) |
| G-C CPU-only unit | W4 checker | MoE → 3 classes/18480; dense 8B → empty; exit 0 |
| G-F records | transcript + ledger into artifacts/gg/; Recipe C updated | notes updated with the real captured output |

## 5. Risks / discipline

- **Never mid-run**: both edited modules are imported by every ladder cell —
  implementation starts only after `GG_LADDER_ALL_DONE` (checked via
  `grep -c OBSERVE_DONE logs/gg_ladder/ladder_run.out` = 38).
- **Template drift**: the config-derived dense parameter template must stay in
  lockstep with the ruleset model — W4 asserts it against the real 8B config
  every run (and the 8B observe is the standing integration check).
- **Fail-closed invariant**: the decline must precede ANY `safe_open` tensor
  read (the whole point — fail before loading 30B shards onto cards).
- Rollback: the check is additive; revert = remove the two insertion lines.

## 6. Deliverables

`vllm_compat_il.py::serve_surface_decline` + the two shim_engine insertions ·
`tests/gg_serve_surface_check.py` (CPU-only) · ladder-driver NI wiring (W5) ·
Recipe C transcript update · ledger + transcript artifacts under
`artifacts/gg/serve_surface_2026121x/`.

## 7. References

`tests/gg_moe_serve_exception.py` (tonight's classifier — the W1 seed) ·
`artifacts/m12/m12_moe_ni_gate_20261211/ni_summary.json` (the class table
seed) · `infinitorch/ni.py` (the contract; module docstring) ·
`vendored_vllm/vllm_compat_il.py:534` (`load_tp_weights` — the current
failure site) · `tests/m8_vllm_paged.py:316` (`load_model_weights`) ·
Recipe C of the shimming quickstart (the exception being upgraded).
