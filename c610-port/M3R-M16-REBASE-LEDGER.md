# M3R ledger 鈥?the series rebased onto v2026.12.15-shim-v3-m16-dec-ni-adapterplan

Executed 2026-12-15 (M3R steps 1-3 + 4 of PLAN R2). Series: 24 patches on
the m16 base (base 6380cd4 lineage), AM_M16_OK on a fresh repo.

## Source-of-record pins (all verified)
- InfiniLM aab60461 / InfiniCore 78a7c159: UNCHANGED from the v2 base 鈥?  already the m16 target pins. IL seam identity PROVEN (tj-112 infinilm
  == C610 tree, 69/69 py md5s; the P9 graft is superseded upstream,
  absorbed by the v2 base itself).
- InfiniTorch 7bdc4e8 -> 8ae272b: DEFINITIVE vs git 8ae272b (PC-side
  archive extraction, LF-safe): 33/35 files byte-identical to tj-112
  live; moe.py + memory/cache_schema.py taken FROM THE TAG (tj-112 live
  carries post-tag drift on exactly those two); ni.py = the DEC edit
  (ni_raise attach=); worktree-only extras (quant_ops.py, top-level
  registry.py/cache_schema.py) NOT carried 鈥?absent from the tag and
  unimported by the DEC builds.
- shim_engine.py = DEC build 7be825a0 (tag pin, live-matched; the
  backup chain 2060fe0d -> 4aefc422 -> ca964d9e -> 7be825a0 archived).
- vendored_vllm/vllm_compat_il.py = DEC build 45abd450 (live source of
  record). The SUBMODULES-STATE pin "a2de7cfc" is STALE (no file on
  tj-112 matches it); DEC chain 47df5e16 -> 75b48c84 -> 29d0bcb1 ->
  45abd450 archived from the worktree backups. 13/13 other vendored_vllm
  files byte-identical to the bs1 layer 鈥?the bs1 batched decode
  protocol IS in the DEC builds.
- vendored_vllm/vllm_qwen3_moe_model_v3.py = NEW 26e56b83 (note pin
  2a97641a stale). tests/: adapter_plan_probe 31bb9c55 + proofs
  15bebc26 (tag-exact); run_blocked_probe.sh cited upstream is ABSENT
  on tj-112 (recorded).

## Conflict ledger (am 0005..0025; 0002/0003/0004 re-landed/absorbed)
- 0002 (P6): RE-LANDED 鈥?same 5 device-type sites verified on the DEC
  engine (anchors at lines 50/159/192/1036/1038/1404 of 7be825a0).
- 0003 (engine restore from bs1 tags): ABSORBED by the base (the base
  carries the DEC pod + the bs1-layer vendored_vllm/tests directly).
- 0004 (P6b): RE-LANDED 鈥?7 infinitorch files byte-identical to the v2
  base (DEC touched only ni.py; its P6b anchor region survived), 2
  compat_il sites anchor at DEC lines 903/936.
- 0005..0009: applied CLEAN.
- 0007 (M3 WIP dispatch): RE-ANCHORED, one commit (d3beb7e):
  * worker/init legacy config load -> AutoConfig(trust_remote_code=True)
    (minicpm5 needs the remote-code config; the DEC registry seam stays
    untouched and OFF by default);
  * model_type from hf_config (both sites) 鈥?the DEC kept the hardcoded
    "qwen3" in the legacy path;
  * loader-check sample-key tolerance re-anchored on the legacy _PLAN
    branch + check loop (the DEC rule-driven branch needs nothing 鈥?    grammar-driven);
  * legacy vendored-model dispatch via the DEC face's parameterized
    bind_vendored_model (engine passes the target when registry OFF);
  * minicpm5 class name in the DEC face's selection (MiniCPM5MoEForCausalLM);
  * P13 operator-asserted surface gate re-anchored into the DEC
    serve_surface_decline (retires at M3P.1 per plan).
- 0008, 0009: applied CLEAN.
- 0010 (M3DBG2 instrumentation): RE-ANCHORED, one commit 鈥?the DEC
  TPQwen2MLP moved (bs1 ~531 -> DEC 560), math text identical; the
  M3DBG2 block re-inserted verbatim.
- 0011..0025: applied CLEAN (P22 clone guards and the P23 sync lines
  ride in OUR vendored minicpm5 file 鈥?byte-identical replay; ARDBG
  hooks re-landed in the DEC TPRowParallelLinear by 0019/0024 cleanly).

## De-dup ledger (M3 scar site -> DEC seam owner)
- config class selection: DEC registry seam (registry ON) + our
  AutoConfig generalization (registry OFF legacy path).
- model_type propagation: DEC model-kind decoupling owns the registry
  path; legacy path generalized by the re-land.
- loader sample keys: DEC loader_plan grammar owns the registry path;
  legacy tolerance re-landed.
- vendored model binding: DEC face parameterized (vendored_model arg) 鈥?  our dispatch is now a 3-line legacy selection, not an if/elif edit.
- P13 env flag: RETAINED (the legacy serving gate for minicpm5 until
  M3P.1 registers minicpm5_moe; never a second mechanism 鈥?M3P.1
  retires it).
- P22/P23: UNCHANGED OWNERSHIP (the vendored minicpm5 file is ours;
  replayed byte-identical). P23 hardware re-proof on the DEC build is
  STILL OWED (M3R step 5) 鈥?the AR/stream structure of compat_il
  changed (blocking _tp_allreduce; "F-M8-P1-8 barrier stays here").
- NOT in this tag: m15b-ff-m4-aringraph (sibling line) 鈥?no conflict.

## Next (M3R steps 5-6)
- Rebuild the C610 runtime tree from this series; clean boot (no debug
  envs) on cards 0/1; the M3 gate checklist + coherence probes +
  determinism = M3 formal exit; P23 re-proof via the ARD/coherence
  cycle (env-gated instrumentation stays available).
