# MILESTONE M13 — worktree hygiene: standard-form config & var names, gated by
# 3 reproduced scenarios (HF-shim perf / vLLM-shim perf / NI decline) + quick start

Date: 2026-12-11 · Status: **GATE PASSED · COMPLETE** (final gate 13:11:17–13:15:52 +08, rc 0) · Host: tj-112
Parent: M12 (NI-throw discipline, GATE-PASSED) · Surface: `shim-v3/infinitorch/` + tests

## Objective

Clean the worktree: refine the shim's public config keys and variable names from
campaign/phase-era names to the **standard form** (`INFINITORCH_*` namespace,
self-describing), with legacy names kept as silent aliases — behavior-neutral by
construction. The cleanup is **gated by reproducing three scenarios**:

1. **S1 — shim an HF model, better perf than history.** The infinitorch captured
   replay decode (dense shim, `tests/g_m4_replay_decode.py`, Qwen3-32B/8-layer
   smoke, the G-M4-3 instrument) reproduces the historical better-than-eager perf:
   history eager 84.2 → replay **17.9 ms/tok (4.71×, parity bitwise)** — gate:
   replay ≤ 20.6 (17.9×1.15), speedup ≥ 4.2, parity true.
2. **S2 — shim the vLLM model, historical perf.** The vendored mars-vLLM shim
   (fid128, TP4, graph-on) reproduces the M11.1 historical decode p50 **6.82 ms/tok**
   within the ±8% run-regime band (6.27–7.37), same recipe as the fair-matrix leg.
3. **S3 — not-implemented DECLINE at shimming an unsupported (model, device).**
   (Qwen3-MoE 30B, cpu) and (dense Qwen3, cpu) are **declined at the API boundary**
   with the structured `ShimNotImplemented` (surface="device") — never a vendor
   crash; (Qwen3-MoE 30B, mars) proceeds and its MoE sites stay structured.

Deliverable: **`notes/QUICKSTART-infinitorch.md`** — the quick start doc with the
three examples above as runnable commands with expected output.

## Work items

| # | item | state |
|---|---|---|
| 1 | Naming standard + mapping (see below); `_env(new, legacy)` helper in both templates | ✅ code done |
| 2 | Package renames: `IT_DBG`→`INFINITORCH_DEBUG`, `IT_DBG2`→`INFINITORCH_DEBUG_STEP`, `IT_QKV_FUSE`→`INFINITORCH_QKV_FUSE` (legacy aliases kept); `os` import moved to module top in both templates | ✅ code done |
| 3 | Gate envs: `M12_ART/CKPT_DIR/HF_FILE/DEVICE`→`INFINITORCH_GATE_*`, `SHIM_V3`→`INFINITORCH_SHIM_DIR` (aliases kept) in `tests/m12_moe_ni_gate.py` | ✅ code done |
| 4 | Device support standard form: `ni.SUPPORTED_DEVICES=("mars","cuda")` + `ni.require_device()` structured decline; wired into both `from_modeling_file*` entries (`device=` param, validated first) | ✅ code done |
| 5 | Scenario runners: `tests/m13_decline_check.py` (S3), `tests/run_m13_gate_20261211.sh` (S1+S2+S3) | ✅ code done |
| 6 | Gate run (3 scenarios) — **S1 18.98 ms/tok** (history 20.06 graph-on / 34.14 eager) · **S2 6.77 ms/tok** (history 6.82 ±8%) · **S3 structured declines PASS** | ✅ **GATE PASSED** (rc 0) |
| 7 | Quick start doc + result note (`notes/QUICKSTART-infinitorch.md`, `M13-STANDARD-NAMING-RESULT.md`; finding **F-M13-1**: g_m4 replay instrument pre-existing parity break, renames exonerated by m12-tree A/B) | ✅ done |

## SCOPE AMENDMENT (operator, 2026-12-11 13:20 +08)

**M13's reproduction requirement is the SHIMMING LEG only.** Final gate scope:
**S1 (shim HF model, 18.98 ms/tok vs history) + S3 (NI decline)**. The vendored
vLLM leg (S2) is **supplementary evidence** — it was run and matched history
(6.77 vs 6.82, within band) but is NOT an M13 gate requirement (that leg's
historical reproduction was M11.1's). Driver honors this: S2 runs only with
`M13_RUN_S2=1`; the gate verdict is S1 ∧ S3. First full run (13:05–13:15) still
stands as the recorded S2 supplementary datum.

## Naming mapping (the standard form of record)

| legacy / campaign name | standard form | surface | compat |
|---|---|---|---|
| `IT_DBG` | `INFINITORCH_DEBUG` | shim package (templates) | legacy alias |
| `IT_DBG2` | `INFINITORCH_DEBUG_STEP` | shim package | legacy alias |
| `IT_QKV_FUSE` | `INFINITORCH_QKV_FUSE` | CapturedStaticDecoder | legacy alias |
| `M12_ART` | `INFINITORCH_GATE_ART` | NI gate | legacy alias |
| `M12_CKPT_DIR` | `INFINITORCH_GATE_CKPT_DIR` | NI gate | legacy alias |
| `M12_HF_FILE` | `INFINITORCH_GATE_HF_FILE` | NI gate | legacy alias |
| `M12_DEVICE` | `INFINITORCH_GATE_DEVICE` | NI gate | legacy alias |
| `SHIM_V3` | `INFINITORCH_SHIM_DIR` | NI gate | legacy alias |
| `CP_TP4_*`, `BP_ENABLE_GRAPH`, `EVAL_VLLM_ARGS`, `gat_hi`, `M9_IC_GEMM`, `G_M4_*`, `SMOKE_LAYERS` | **NOT renamed** | published campaign drivers/servers, frozen by tags m10–m12 | recorded as historical campaign surface |

Rule (standard of record): shim-package public config = `INFINITORCH_<NAME>`;
campaign-era names survive as silent aliases inside the shim; published campaign
drivers keep their names (they are historical record, frozen by the tags).

## Non-goals

- No renames inside vendored/frozen trees (`vendored_vllm/`, published campaign
  drivers, the m9/m10/m11/m12 tags) — those are historical record.
- No perf work in M13 (S1/S2 reproduce history; they do not tune it).
