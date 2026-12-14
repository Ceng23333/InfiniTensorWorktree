# TRUE submodule state of tag v2026.12.15-shim-v3-m16-dec-moe30b
# (M16-DEC: model-kind decoupling + Qwen3-MoE compatibility, 2026-12-15)

Advances InfiniTorch ONLY: ea4d1886 = the DEC seams + MoE surface on top of
the freeze import 7bdc4e8 (5 new files; zero edits to existing files).
InfiniCore / InfiniLM pins are UNCHANGED from
v2026.12.14-shim-v3-m15b-clean-freeze-bs1-submod (e7046b92).

| Leaf | Pin commit | Change vs bs1-submod |
|---|---|---|
| InfiniCore | 78a7c159755c695fe8f2793ffb290e6a4f688605 | unchanged |
| InfiniLM | aab604616b316ef5af56727bcbc6c58a37b06b9c | unchanged |
| InfiniTorch | ea4d1886bf5cba7aa824ff8200c9b7eb16fb1766 | +5 files: hf/registry.py (model-kind registry), dist_plan.py (TP shard plan table), loader_plan.py (checkpoint key grammar), memory/cache_schema.py (per-layer cache records), moe.py (bridge-tier MoE math — HF-parity bitwise eager, capture-safe fixed-slot variant) |

Campaign gates of record (MILESTONE-M16-DEC-decoupling-compat-20261215.md,
sections 10-15; local workspace + tj-112:/private/zenghua/projects/
infini-torch-shim/M16-DEC-docs/):
- DEC-M1 dense-identity A/B: 53.00 vs 53.23/51.34 ms/tok (+-10% gate);
  plan resolution 216/216, legacy 0; NI 0 rows; local proofs 29/29.
- DEC-M2 Qwen3-30B-A3B-Instruct-2507 TP4: eager bring-up 574.04 ms/tok
  sanity-green (iter-10); captured fixed-slot MoE segB **173.53 ms/tok <=
  178.73 goal** (native eager-paged 162.4776 x 1.10) — dec-m2-30b-a3b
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
(8692066e46f7… / 62db3a868ba5…, 1,832 + 2,338 files). This commit converts
them to submodule gitlinks at pins whose trees are the reconstructed
verified content, and adds InfiniTorch as a third leaf.

