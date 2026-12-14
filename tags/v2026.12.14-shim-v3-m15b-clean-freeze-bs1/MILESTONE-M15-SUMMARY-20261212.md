# MILESTONE M15 — SUMMARY (tj-112 lustre)

Date: 2026-12-12 · State: **COMPLETE — all committed gates PASS** (`M15_DONE`) ·
Tail open: documentation + vendor upstream commit/co-sign (no gates) ·
Convention (operator directive 2026-12-12): a summary like this is left in tj
lustre at every BLOCKED or COMPLETE transition of a milestone.

## One-paragraph verdict

M15 hosts the shimming model instances INSIDE the production InfiniLM stack —
via the vendor's own `model_backend=="shim"` seam (M4-S1/W13 duck-typed
`ShimInferEngine` slot; C++ InferEngine untouched as default/fallback) — with
the `vllm_compat_il` vendored ruleset resolving the vLLM-instance blockers
(B1–B5 delivered; B6 accepted; B7 deferred to M15b). Both instances served
fid-class traffic through the production OpenAI server at 8B TP1 graphs-off
B=1: **G-A PASS, G-B PASS**, the campaign rerun proves the work regresses
nothing (**G-R PASS**: captured_tp fid128 in-band; native entry 19.25 ms/tok
vs the 28.99 anchor) — **verdict PASS, `M15_DONE`**.

## Gate results (artifacts: `shim-v3/artifacts/m15/gate_result_final.json`)

| gate | result | datum |
|---|---|---|
| G-0 ruleset bench | PASS (17:03:47) | 0.6B bitwise vs v3 ground truth; NI ledger 0 declines; 8B prototype both instances sane → `M15_RULESET_DONE` |
| G-A seam fid128 (V = ruleset) | PASS ×2 | fallback decode: 10/10, 0 err, 1280 tok, **182.54 ms/tok**; kernel-bound first run: 10/10, 0 err, **196.66 ms/tok**; same-day BP-TP1 native reference 28.64 ✔ |
| G-B seam fid128 (H = HF-bound) | PASS | 10/10, 0 err, 1280 tok, **230.09 ms/tok** (first run hit a transport-close race; rerun clean — data healthy in both) |
| G-R campaign rerun | PASS | R1′ captured_tp fid128 **in-band** (25.15 ±8%) on cards 4–7; R2′ native entry (cards 0–3, graph-on + tune4): **19.25 ms/tok** vs anchor 28.99 (band ≤31.89), 10/10, 0 err → `M15_HOSTED_DONE`, `M15_DONE` |

## What landed (all under `shim-v3/` unless noted)

- `vendored_vllm/vllm_compat_il.py` — the M15 ruleset: StepContextFeed (E1
  adapter), PagedAttentionIL (fallback score math + E2 kernel path),
  config stubs, load_weights port, greedy argmax, REGIME declaration.
- `shim_engine.py` — W3′ seam engine at the confirmed spec (pool from the
  engine's PagedKVCacheConfig; E1 consumed verbatim; instance switch
  `INFINITORCH_M15_INSTANCE=vllm|hf`).
- `infinitorch/dist.py` — `noop` TP1 lowering (il_engine = M15b).
- E2 exposure (vendor tree, additive, md5-recorded): `ops.hpp` wired +
  `infinicore.ops.mha_kvcache` wrapper — the orphaned flash::mha_fwd_kvcache
  op made python-callable. Kernel-bound serving datum: 196.66 ms/tok (recorded).
- Probes/drivers: `tests/m15_ruleset_first_break.py`,
  `tests/m15_provider_proto.py`, `tests/run_m15_gate_20261213.sh`,
  `tests/run_m15_ga_seam_20261212.sh`, `tests/run_m15_gb_seam_20261212.sh`,
  `tests/run_m15_gr_r2_20261212.sh` (+ the G-R R1 stage inside
  `tests/run_m15_gr_20261212.sh`).
- Docs: `notes/M15-provider-interface-sketch.md` (spec, operator-confirmed),
  `notes/M15-il-provider-ARCH-asbuilt-20261212.html` (as-built architecture),
  `notes/PLAN-M15-completion-20261212.md` (executed completion plan),
  `notes/PLAN-M15-il-provider-ruleset-20261212.md` (plan v5).

## Findings the next person needs (each cost real time — read before touching)

1. **ic runtime registration is import-order dependent**: in host processes
   where infinilm's stack initializes the ic context first, the shim MUST
   call `ic.context.set_device(ic.device("mars", 0))` or every ic allocation
   asserts (`getOrCreateRuntimeLocked`, context_impl.cc:47).
2. **`infinilm.server.inference_server` predates the shim slot for serving**:
   `--model-backend` is an ADDITIVE patch (base_config arg + server pass +
   AsyncLLMEngine plumb — applied on this pod, compile-verified; commit it
   upstream per WD below).
3. **`from_modeling_file` binds structure and reads the checkpoint CONFIG
   only — weights are NOT loaded** (M13 never generated, so this was
   invisible until M15). Load explicitly (see `shim_engine.py::_load_hf_bound`).
4. **Scheduler block ids are bookkeeping-only** for the shim pool: use the
   engine-shaped CONTIGUOUS virtual table (tests-server contract); the
   manager's physical LIFO blocks are internal (S2 note, recorded in the
   proto A/B artifact).
5. **pybind internals mismatch hazard**: a hand-rebuilt `_infinicore`
   (g++ + pybind 2.13.6 headers from /private/zenghua/tools) breaks the
   ic→infinilm enum crossing on the NATIVE path (InferEngine ctor TypeError).
   Per the R-D bisect, the serving runtime was RESTORED to the pre-exposure
   build (md5 5a50787a…; the exposure rebuild is `.bak-m15e2` + `/tmp`
   artifacts). The E2 SOURCE patch is staged for the vendor's xmake/pybind
   build, which produces compatible modules; the binding then re-activates
   (`ILKernelFace.bind_from_pool` — proven in the kernel-bound A/B).
6. The M4-S1 QUICKSTART-era `projects/infini-torch-shim` tree is NOT the M15
   seam — the M15 seam lives in THIS tree (`shim-v3/shim_engine.py`).

## Remaining (owner)

- WD (vendor): upstream-commit the exposure source patch + the
  `--model-backend` serving plumbing; sketch co-sign
  (`notes/M15-provider-interface-sketch.md`); record branch/build stamp.
- WE (docs): `notes/RESULT-M15-il-provider.md` (numbers only from the gates),
  QUICKSTART seam-hosted rows + the from_modeling_file caveat, M15b carry-over
  (il_engine lowering, TP4 gates, E2 runtime binding after the vendor rebuild),
  lock + publish (tag `v2026.12.xx-shim-v3-m15-ilprovider`).

## Pointers

plan v5: `notes/PLAN-M15-il-provider-ruleset-20261212.md` · completion plan:
`notes/PLAN-M15-completion-20261212.md` · as-built architecture:
`notes/M15-il-provider-ARCH-asbuilt-20261212.html` · final gate artifact:
`artifacts/m15/gate_result_final.json` · fiducials:
`artifacts/m15/m15_il_provider_gate_20261213/proto_fiducial.json` ·
E2 A/B: `artifacts/m15/m15_e2_kernel/ab_vs_fallback.json`
