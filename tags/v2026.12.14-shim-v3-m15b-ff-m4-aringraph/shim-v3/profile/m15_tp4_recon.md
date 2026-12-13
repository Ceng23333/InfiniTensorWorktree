# S0 RECON — TP4 support for the shim seam leg (verdict: TP1-ONLY)

Written: 2026-12-12 22:3x +08 · Host: tj-112 · Verdict evidence gathered live
before kickoff of campaign `shim-profile-8b` (plan
`PLAN-M15-SHIM-PROFILING-AUTOHELIX-20261212.md`, stage S0).

## Verdict

**The seam cannot serve TP4 today.** TP4 for the shim leg is exactly the
deferred M15b work (il_engine lowering / ruleset sharding rules), not a
config knob. Per plan risk R-H, the S0 gate therefore registers the enabling
work as the FIRST source lever `L-tp4` and the campaign proceeds on the
working committed harness (stage-1 TP1), which measures H1/H2/H3/H5/H6
directly; H4 (TP4-specific) is `blocked-tp4`.

## Evidence (live reads, 2026-12-12)

1. `InfiniLM/python/infinilm/llm/model_runner/model_runner.py`:
   the shim branch (`config.model_backend == "shim"`, M4-S1/W13) constructs
   `ShimInferEngine(config, cache_config)` — **no `DistConfig`, no TP
   communicator**. The native branch builds
   `InferEngine(... DistConfig(config.tensor_parallel_size, ...))`; the TP
   communicator creation lives only there.
2. `shim-v3/shim_engine.py` (311 lines): zero occurrences of rank /
   world_size / ccl / hccl / tensor_parallel. The engine has no per-rank
   concept; the facade executes the whole model on real-torch(mars) in the
   server process.
3. The production server already plumbs the knobs
   (`inference_server.py`: `tensor_parallel_size`, `model_backend` →
   `EngineConfig` — the M15 WA.0 patch) but the shim path ignores
   `tensor_parallel_size` by construction.
4. Ruleset sharding rules (the designed TP4 mechanism for the V instance)
   and the `il_engine` lowering were explicitly deferred to M15b
   (`notes/PLAN-M15-il-provider-ruleset-20261212.md` non-goals).

## Consequence for the campaign

- `L-tp4` (enabling lever) registered in `profile/autohelix_request.json`
  via H4's status `blocked-tp4` + the lever backlog; it is InfiniLM-source
  work (model_runner shim branch + shim_engine TP + ruleset sharding rules)
  and is a PROJECT, not an afternoon lever — surfaced for operator decision
  before S5 would pick it.
- Stage-1 baseline pinned on the working leg (TP1 fallback decode); the
  goal metric `shim_decode_ms_tok` and its accounting family are unchanged.
- H4 stays `blocked-tp4` until `L-tp4` lands; H6's TP4 variant likewise.
