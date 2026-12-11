# M13 RESULT — standard-form naming cleanup, gated by the SHIMMING LEG
# reproduction + the NI decline (operator scope amendment 2026-12-11 13:20 +08)

Date: 2026-12-11 · Status: **GATE PASSED** (final gate 13:11:17–13:15:52 +08, rc 0;
re-scoped rerun 13:21 +08) · Host: tj-112
Host: tj-112 · Tree: `shim-v3` (infinitorch package + gate/quickstart entry points)
Parent: M12 (NI-throw discipline) · Companion doc: `notes/QUICKSTART-infinitorch.md`

## What was cleaned (behavior-neutral by construction)

Config/var names refined to the standard `INFINITORCH_*` namespace; every legacy
name kept as a **silent alias** (old scripts keep working; the mapping is the
standard of record — full table in `MILESTONE-M13-STANDARD-NAMING-20261211.md`):

| legacy | standard | surface |
|---|---|---|
| `IT_DBG` | `INFINITORCH_DEBUG` | templates |
| `IT_DBG2` | `INFINITORCH_DEBUG_STEP` | templates/CapturedStaticDecoder |
| `IT_QKV_FUSE` | `INFINITORCH_QKV_FUSE` | CapturedStaticDecoder |
| `M12_ART` | `INFINITORCH_GATE_ART` | NI gate |
| `M12_CKPT_DIR` | `INFINITORCH_GATE_CKPT_DIR` | NI gate |
| `M12_HF_FILE` | `INFINITORCH_GATE_HF_FILE` | NI gate |
| `M12_DEVICE` | `INFINITORCH_GATE_DEVICE` | NI gate |
| `SHIM_V3` | `INFINITORCH_SHIM_DIR` | NI gate |

Also standardized: `os` import moved to module top in both plan templates; device
support declared in standard form — `ni.SUPPORTED_DEVICES=("mars","cuda")` +
`ni.require_device()` — wired into BOTH `from_modeling_file*` entries so an
unsupported **(model, device)** pair is declined at the API boundary with the
structured `ShimNotImplemented` (surface="device"), before any compute.
Published campaign drivers (`CP_TP4_*`, `BP_ENABLE_GRAPH`, `EVAL_VLLM_ARGS`,
`gat_hi`, `G_M4_*`, `SMOKE_LAYERS`, `M9_IC_GEMM`) are NOT renamed — historical
record, frozen by tags m10–m12.

## Gate — 3 scenarios (driver `tests/run_m13_gate_20261211.sh`, artifacts
`artifacts/m13/m13_std_naming_gate_20261211/`)

| scenario | instrument | history | reproduced | verdict |
|---|---|---|---|---|
| **S1 shim HF model — THE SHIMMING LEG (gate requirement)** | InfiniLM shim server, Qwen3-8B HF ckpt, paged + graph ON, fid128 (10 req greedy, the M11.1 BP-leg recipe) | graph-on 20.06 ms/tok; eager history 34.14 | **18.65 ms/tok** (re-scoped rerun 13:24–13:26), rc 0, 10/10 req, 1280 tok, `enable_graph_compiling: true` | **PASS** (≤21.66 band; ≪ eager history) |
| **S3 NI decline on unsupported (model, device)** (gate requirement — it gates the shimming API) | `tests/m13_decline_check.py`: (Qwen3-MoE 30B, cpu), (dense, cpu), (moe, mars) | M12 contract (structured throws) | (·, cpu) → `ShimNotImplemented [device/cpu]` at the API, before compute; (moe, mars) proceeds, sites stay structured | **PASS** |
| S2 shim vLLM model — **SUPPLEMENTARY only** (scope amendment; not an M13 gate requirement) | vendored mars-vLLM shim, TP4, `enforce_eager: false`, fid128 | 6.82 ms/tok (M11.1 fair matrix) | 6.77 ms/tok, rc 0, 10/10, 1280 tok, eager=false recorded (first full run 13:05–13:15) | supplementary PASS |

First-gate attempt corrections (recorded for honesty): S1 v1 read the graph flag
from the wrong JSON key (perf itself passed: 19.56); S2 v1 omitted
`EVAL_VLLM_ARGS` from the server env, so the vLLM shim ran its DEFAULTS
(tp1/eager/4096 → 29.04 ms/tok, i.e. the TP1-eager band) — both fixed and the
final gate rerun clean end-to-end.

## Finding F-M13-1 (surfaced by S1 v0, pre-existing, renames exonerated)

The `tests/g_m4_replay_decode.py` captured-replay instrument FAILS parity on the
current tree lineage: captured tokens degenerate to one repeated token, replay
reads ~3.5 ms/tok (implausibly fast), 41 segments vs 32 in the Dec-8 artifact.
**A/B proof the M13 renames are innocent:** the identical failure reproduces on
the PRE-M13 tree (m12 tag snapshot): eager 82.3/replay 3.5/parity False vs
current 82.4/3.5/False. The break entered between the M4-era pass
(`g_m4_fixed8.json`: eager 84.2 → replay 17.9, 4.71×, parity true, 32 segments)
and the m12 tag. Follow-up (next milestone candidate): bisect CapturedStaticDecoder
against the M4-era layout (pre_attn/tail segments are the newcomers).

## Files

`tests/m13_decline_check.py`, `tests/run_m13_gate_20261211.sh`,
`notes/QUICKSTART-infinitorch.md` (the 3 examples as runnable commands),
`artifacts/m13/m13_std_naming_gate_20261211/` (s1/s2 latency JSONs with
`m13_gate` verdicts, s3_decline.json, gate_result.json),
`logs/m13/m13_std_naming_gate_20261211/`.
