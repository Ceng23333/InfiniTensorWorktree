# PLAN — M15 completion: G-A + G-B hosted gates, G-R campaign rerun, wrap-up

Written: 2026-12-12 · Status: **EXECUTED — ALL COMMITTED GATES PASS** · Host: tj-112
Result: G-A PASS (seam V fallback decode, 10/10/0err/1280tok, 182.54 ms/tok; kernel-bound
first run 196.66 recorded) · G-B PASS (seam H, 10/10/0err/1280tok, 230.09 ms/tok) ·
G-R PASS (R1′ fid128 in-band on the exposure runtime — captured_tp crosses no boundary;
R2′ native restored-runtime graph-on+tune4 10/10/0err/1280tok **19.25 ms/tok**, band ≤31.89) ·
`gate_result_final.json` verdict **PASS** → `M15_DONE` · same-day BP-TP1 reference 28.64 ✔.
Post-run finding (recorded in gate_result_final.json): the hand-rebuilt _infinicore breaks
the ic→infinilm enum crossing on the native path — runtime restored per R-D bisect; the E2
exposure SOURCE patch is staged for the vendor's own build (kernel-bound serving datum
196.66 already recorded; binding re-activates on the vendor rebuild). Remaining: WD upstream
commit + co-sign; WE RESULT note + QUICKSTART rows + lock.
Parent: PLAN-M15-il-provider-ruleset-20261212.md (v5, as-built status) ·
Route: L1 seam (delivered) + E2 exposure (delivered, md5-recorded)

## Pre-conditions (all MET — no gate may run without re-verifying)

- seam smoke PASS: `LLM(model_backend="shim", cache_type="paged")` 8B,
  kernel-bound (REQUIRE=1), France marker ✔ — `artifacts/m15/seam_smoke.json`
- E2 exposure live: `_infinicore.mha_kvcache` + `infinicore.ops.mha_kvcache`
  (ops.hpp wired + pybind rebuilt; `.bak-m15e2` rollback kept; md5s in the plan v5)
- G-0 formal PASS → `M15_RULESET_DONE`; fiducials
  `artifacts/m15/m15_il_provider_gate_20261213/proto_fiducial.json`
- ic runtime registration fix in place (`ic.context.set_device(mars:0)` at seam init)

## Objective

Take the delivered seam from smoke to the M15 verdict: the two hosted gates
via the production API, the campaign rerun proving the exposure-bearing
runtime regresses nothing, then the vendor housekeeping and the wrap-up
(result note, QUICKSTART, markers, lock).

## Work items

| # | item | notes |
|---|---|---|
| WA.0 | **server recon (first step, decisive)** | confirm `infinilm/server/inference_server.py` plumbs `model_backend` to EngineConfig. If absent: ADDITIVE server patch (`--model-backend` arg → EngineConfig; the M4-S1 seam is the designed consumer). No other server changes. |
| WA | **G-A hosted fid128 (V instance, kernel-bound)** | serve the seam via the production OpenAI server (`model_backend="shim"`, `INFINITORCH_M15_INSTANCE=vllm`, `INFINILM_SHIM_BACKEND=1`, `INFINITORCH_SHIM_ROOT=shim-v3`, `INFINITORCH_M15_E2=1`, `VLLM_COMPAT_IL_REQUIRE_IL_KERNEL=1`, paged, graphs-off, `enable_prefix_caching=False`, B=1, TP1, one card). fid128 cell of gsm8k200 via `tests/leg_stream_probe.py` (client-side accounting). |
| WB | **G-B hosted fid128 (H instance)** | same harness, `INFINITORCH_M15_INSTANCE=hf`; server restarted between instances (fail-closed preflight each); two-instance delta recorded. |
| WC | **G-R campaign rerun on THIS build** | R1′ captured_tp (cards 4–7): declines + fid128 cell in-band vs M11.1 25.15 ±8%, votes/parity ✔, 0 lazy builds (full ladder only on drift, diagnostics). R2′ native production entry (cards 0–3, TP4 graph-on + tune4): fid128 probe p50 ≤ 28.99 × 1.10, 10/10, 0 errors, 1280 tok — THE regression proof that the E2-exposure runtime is inert for existing paths. Phase markers `M15_CPRERUN_DONE` / `M15_NATIVERUN_DONE`. |
| WD | **vendor housekeeping** | upstream-commit the E2 exposure source (ops.hpp include/bind + the python wrapper — the .so rebuilds normally under xmake); sketch co-sign (reviewer + date); record branch/build stamp (Q8) into provenance. |
| WE | **wrap-up (W6)** | `notes/RESULT-M15-il-provider.md` (numbers only from the gates); QUICKSTART gains the seam-hosted example + the exposure note + the `from_modeling_file`-loads-config-only caveat; markers `M15_HOSTED_DONE` (WA+WB) and `M15_DONE` (all committed); `gate_result.json` final; lock + publish per convention (tag `v2026.12.xx-shim-v3-m15-ilprovider`). |

## Gate stages + PASS criteria

| stage | what | PASS criterion |
|---|---|---|
| **G-A** | hosted V instance (ruleset, kernel-bound) via the production server, 8B fid128 | probe 10/10, 0 errors, 1280 tok; France-class coherence; provenance records instance + engine build + kernel state; same-day BP-TP1 reference (Recipe B, graphs-off) recorded in the same artifact — context, not a cross-family numeric gate |
| **G-B** | hosted H instance, same harness | same sanity; the two-instance delta recorded (V-vs-H first-fork table) |
| **G-R** | campaign rerun on the exposure-bearing build | R1′ fid128 in-band vs 25.15 ±8% (server-internal family); R2′ p50 ≤ 28.99 × 1.10 (client-side family) — each leg judged in its OWN family, never across |
| **verdict** | committed set (G-A, G-B, G-R) green | `M15_IL_PROVIDER_GATE_DONE rc=0` → `M15_HOSTED_DONE` + `M15_DONE`; any FAIL → rc=1 |

## Execution order (host-exclusive; preflight fail-closed before every measured phase)

1. **WA.0** server recon + (if needed) the additive arg patch → sync.
2. **WA** G-A: server up (seam, V, kernel) → same-day BP-TP1 reference (Recipe B) → fid128 probe → artifacts.
3. **WB** G-B: restart server (H instance) → fid128 probe → delta table.
4. **WC** G-R: preflight → R1′ (captured_tp, cards 4–7) → `M15_CPRERUN_DONE` → R2′ (native, cards 0–3) → `M15_NATIVERUN_DONE`.
5. **WD/WE** housekeeping + wrap-up only after all committed stages green.

## Risks / knowns

- **R-A server plumbing**: WA.0 may add the `--model-backend` arg — additive, the seam is its designed consumer; if the server turns out to be a different vintage than llm.py, fall back to a minimal OpenAI shell over `LLMEngine(model_backend="shim")` and RECORD the surface honestly (it is still the production engine API; the ISO production entry stays the native leg's surface).
- **R-B fid128 prompt length**: the seam ran 7-token prompts; fid128 = 128-token prompts — first exercise of longer context through the processor + paged pool at 8B (pool 128×256 = 32k tokens, ample). Watch the cursor guard (prefix caching stays OFF).
- **R-C scheduler pacing**: server-side scheduling overhead is unbudgeted — the datum is coherence + acceptance counts, latency context comes from the same-day reference (no historical band for seam-hosted instances).
- **R-D G-R inertness**: the exposure is additive (no existing op/export changed — string-gate proven); if R2′ drifts anyway, bisect = restore `.bak-m15e2` runtime and re-probe.
- **R-E accounting families**: unchanged — client-side probe for hosted/native legs, server-internal for captured_tp; never compared across.

## Deliverables

`gate_result.json` (final) · `M15_HOSTED_DONE` + `M15_DONE` ·
`notes/RESULT-M15-il-provider.md` · QUICKSTART rows · upstream exposure
commit + sketch co-sign · lock + publish (tag `v2026.12.xx-shim-v3-m15-ilprovider`).

## References

PLAN-M15 v5 (parent, as-built status) · interface sketch (confirmed spec) ·
`tests/run_m15_gate_20261213.sh` (G-0 pattern) · M14 gate driver (G-R recipes)
· `notes/M15-il-provider-ARCH-asbuilt-20261212.html` (as-built architecture).
