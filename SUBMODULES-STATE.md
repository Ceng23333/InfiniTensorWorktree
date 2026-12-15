# TRUE submodule state of tag v2026.12.15-shim-v3-m16-dec-ni-adapterplan
# (M16-DEC probe refining: NI declines carry the adapting plan, 2026-12-15)

Advances InfiniTorch ONLY: 8ae272b = the adapter-plan publication on top of
ea4d1886 (2 commits: 9e906a6 adapter-plan declines + 8ae272b leaf-layout
proof fix). InfiniCore / InfiniLM pins are UNCHANGED from
v2026.12.15-shim-v3-m16-dec-moe30b (2b659235).

| Leaf | Pin commit | Change vs dec-moe30b |
|---|---|---|
| InfiniCore | 78a7c159755c695fe8f2793ffb290e6a4f688605 | unchanged |
| InfiniLM | aab604616b316ef5af56727bcbc6c58a37b06b9c | unchanged |
| InfiniTorch | 8ae272b29f05ea65d36c40eaabe08a725d0ded71 | adapter_plan.py (NEW 鈥?torch-free derive/render/decline: config facts, checkpoint key-space scan vs the union rule vocabulary, seam-by-seam gate table, action ladder); ni.py ni_raise(attach=); loader_plan.py union_rules() + ni_decline_unmapped (structured [loader/<class>] decline, quant-scale detection); hf/registry.py all three declines attach the plan + the pod source-of-record state (deepseek_v4 recognition, DEC-M2 lift); tests/ (NEW) adapter_plan_probe.py + adapter_plan_proofs.py (11 torch-free proofs); manifest.md5 regenerated |

Operator goal landed: a brand-new model's decline CARRIES the adapting
plan 鈥?the user derives the work order from exc.adapter_plan, no second
tool run. The productive entry (inference_server.py --model-backend shim)
fails closed exactly as before; the decline is now classified, ledgered,
and self-documenting.

Gates of record (tj-112 shim-v3, 2026-12-15):
- adapter_plan_proofs 11/11 GREEN (torch-free, fresh-clone of 8ae272b).
- DEC-M1 local proofs 39/39 GREEN post-deploy.
- Live declines: tiny-llama [registry/llama] + Qwen4-35B-A3B
  [registry/qwen3_moe:missing_fields] with plans; Qwen3-235B-A22B-int8
  [loader/moe.experts/grouped_gemm] 36,096 weight_scale keys + NI ledger
  row (the DEC-M3 int8 blocker, now self-describing); DeepSeek-V4-Flash-
  0731-W8A8 [registry/deepseek_v4] unchanged + plan attached.
- Regression: dense 8B DEC-OFF observe rc=0, sanity 10/0err/1280tok,
  R-H' genuine-4-rank proofs OK, NI ledger empty.

Pod-only files (NOT in any git tree, per the bs1 convention; tj-112
shim-v3 remains their source of record): shim_engine.py md5
7be825a0770f97c10fe8795db1296ef7 (both loader-gate call sites pass
model_dir for the plan attach; backups *.orig-decm3ni / *.orig-adapterplan);
vendored_vllm/* unchanged from the DEC-M1/M2 documented md5s; tests/
gains adapter_plan_probe.py, adapter_plan_proofs.py, run_blocked_probe.sh
+ dsv4-ref/config.json materialized from the real checkpoint.

# TRUE submodule state of tag v2026.12.15-shim-v3-m16-dec-moe30b
# (M16-DEC: model-kind decoupling + Qwen3-MoE compatibility, 2026-12-15)

# (M16-DEC: model-kind decoupling + Qwen3-MoE compatibility, 2026-12-15)

Advances InfiniTorch ONLY: ea4d1886 = the DEC seams + MoE surface on top of
the freeze import 7bdc4e8 (5 new files; zero edits to existing files).
InfiniCore / InfiniLM pins are UNCHANGED from
v2026.12.14-shim-v3-m15b-clean-freeze-bs1-submod (e7046b92).

| Leaf | Pin commit | Change vs bs1-submod |
|---|---|---|
| InfiniCore | 78a7c159755c695fe8f2793ffb290e6a4f688605 | unchanged |
| InfiniLM | aab604616b316ef5af56727bcbc6c58a37b06b9c | unchanged |
| InfiniTorch | ea4d1886bf5cba7aa824ff8200c9b7eb16fb1766 | +5 files: hf/registry.py (model-kind registry), dist_plan.py (TP shard plan table), loader_plan.py (checkpoint key grammar), memory/cache_schema.py (per-layer cache records), moe.py (bridge-tier MoE math 鈥?HF-parity bitwise eager, capture-safe fixed-slot variant) |

Campaign gates of record (MILESTONE-M16-DEC-decoupling-compat-20261215.md,
sections 10-15; local workspace + tj-112:/private/zenghua/projects/
infini-torch-shim/M16-DEC-docs/):
- DEC-M1 dense-identity A/B: 53.00 vs 53.23/51.34 ms/tok (+-10% gate);
  plan resolution 216/216, legacy 0; NI 0 rows; local proofs 29/29.
- DEC-M2 Qwen3-30B-A3B-Instruct-2507 TP4: eager bring-up 574.04 ms/tok
  sanity-green (iter-10); captured fixed-slot MoE segB **173.53 ms/tok <=
  178.73 goal** (native eager-paged 162.4776 x 1.10) 鈥?dec-m2-30b-a3b
  ledger iter-1 surpass_stop; MoE math parity 22/22 vs modeling_qwen3_moe.
- Pod-only files (NOT in any git tree, per the bs1 convention):
  shim_engine.py (2060fe0d->DEC build a17a94e1+), vendored_vllm/
  vllm_compat_il.py (068587d6->DEC build a2de7cfc+), vendored_vllm/
  vllm_qwen3_moe_model_v3.py (NEW 2a97641a), tests/ (observe drivers +
  moe parity/capture/proto tests). tj-112 shim-v3 worktree remains their
  source of record; DEC backups *.orig-decm1.

# TRUE submodule state of tag v2026.12.14-shim-v3-m15b-clean-freeze-bs1
# (submodule-sha reconstruction, 2026-12-14, gated on bs1 smoke reproduction)

The bs1 freeze tag carried InfiniCore/ and InfiniLM/ as full content trees
(8692066e46f7鈥?/ 62db3a868ba5鈥? 1,832 + 2,338 files). This commit converts
them to submodule gitlinks at pins whose trees are the reconstructed
verified content, and adds InfiniTorch as a third leaf.

