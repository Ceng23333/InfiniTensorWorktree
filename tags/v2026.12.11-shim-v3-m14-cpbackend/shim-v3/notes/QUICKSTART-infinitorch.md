# QUICK START — infinitorch shim (three worked examples)

Updated: 2026-12-11 (M13) · Host class: tj cluster pod with the vendored
InfiniCore/InfiniLM trees (`env_v3.sh` provides the env) · Package:
`shim-v3/infinitorch/` (v3 plan-and-execute shim; the HF modeling file is READ,
never executed — semantics live in the plan templates, heavy ops are ic kernels).

**Which leg is which** (the campaign's three served surfaces — don't mix their
histories):

| leg | what it is | model path | mechanism | fid128 decode |
|---|---|---|---|---|
| **BP** (the shimming leg) | InfiniLM **shim server** — HF checkpoint, native paged path + graph flag | `eval_8b_server_infinilm_paged.py` (InfiniLM) | ic kernels + engine graphs, TP4 cards 0–3 | 20.06 graph-on / 34.14 eager |
| **VL** (the vLLM-shimming path) | vendored mars **vLLM engine** whose model file is shimmed by infinitorch (`vllm_qwen3_model_v3.py`: `import infinitorch as torch`) | `eval_8b_server_vllm.py` (vLLM) | vLLM compiled graphs, TP4 | 6.82 graph-on |
| **CP** (captured TP4 — campaign harness, NOT infinitorch) | `CapturedTP4` = custom per-rank CUDA-graph decoder over the campaign's `TP4Rank` model wrapper (`vendored_vllm/m9_tp4_captured.py` + `m9_tp4_model.py`, torch-only graphs — **no ic kernels, no infinitorch, no vLLM engine**), thread per rank on cards 4–7, eager ctypes infiniccl collectives + per-span pools/lockstep barriers (iters 2–4) | `m11_cp_tp4_server.py` (HTTP shell, port 8813) | per-(layer,span) captured graphs + HCCL | 25.15–31.45 served; 22.36 harness |

Each example below reproduces ITS OWN instrument's history — the numbers are
not comparable across legs (different model size, parallelism, mechanism and
accounting: e.g. Example 2's 163–203 ms/tok at 0.6B/TP1 bridge-paged is the
gm84 instrument's own history; the 22 ms/tok CP-TP4 figure belongs to the
captured-TP4 8B/TP4 harness above and is not reachable from Example 2's path).

Standard-form config (M13): every public knob is `INFINITORCH_*`; campaign-era
names (`IT_*`, `M12_*`, `SHIM_V3`) remain as silent legacy aliases.

```bash
# one-time env (every example below assumes this shell state)
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
cd /private/zenghua/worktrees-xstream-20261207/shim-v3
```

---

## Example 1 — shim an HF model (dense) and get the better-than-history perf

The InfiniLM shim server loads the HF `Qwen3-8B` checkpoint, paged KV, graph
compiling ON (the productive config) — this is **the shimming leg** (M13's gate
requirement). Historical record (M11.1 fair matrix v2): graph-on **20.06
ms/tok** vs the eager history **34.14 ms/tok** — the graph flip IS the better
perf; the quick start reproduces it.

```bash
# server on cards 0-3 (product graph config), then evalscope fid128 (10 req, greedy)
BP_TP=4 BP_DEVICE_IDS=0,1,2,3 BP_ENABLE_GRAPH=1 EVAL_MAX_LEN=8192 \
EVAL_INFINILM_PAGED_LATENCY_OUT=/tmp/it_s1.latency.json \
  nohup /opt/conda/bin/python tests/eval_8b_server_infinilm_paged.py 8810 > /tmp/it_s1.log 2>&1 &
# wait for "ready in <N>s" in /tmp/it_s1.log, then:
/opt/conda/bin/python -m evalscope.cli.cli eval \
  --model qwen3-8b-matrixBP-tp4 --api-url http://127.0.0.1:8810/v1 --api-key EMPTY \
  --datasets general_qa \
  --dataset-args '{"general_qa": {"local_path": "/private/zenghua/evaldata/gsm8k200", \
    "prompt_template": "{question}\nAnswer directly with the final numeric value only (a single number), no explanation.", \
    "metric_list": ["BLEU", "Rouge"]}}' \
  --generation-config '{"max_tokens": 128, "temperature": 0}' \
  --limit 10 --eval-batch-size 1 --timeout 1200 --work-dir /tmp/it_s1_wd
pkill -9 -f eval_8b_server
```

Expected: `decode_ms_per_tok_p50` ≈ **20 ms/tok** (regime band ≤ 21.7; ≪ 34.14
eager), `total_gen_tokens` exactly 1280, `engine_enable_graph_recorded: true`.
M13 gate evidence: `artifacts/m13/m13_std_naming_gate_20261211/s1_bp_fid128.latency.json`.

## Example 2 — infinitorch shimming the vLLM model.py at the historical perf

`vendored_vllm/vllm_qwen3_model_v3.py` is the vLLM v0.30.0 `qwen3.py` model
file **shimmed by infinitorch** (it does `import infinitorch as torch` — every
torch op in the vLLM model runs through the shim). The M8 runner drives that
shimmed model file on the IL paged-KV service and measures decode perf (stage
`gm84`, I=128 O=128 P=1, Qwen3-0.6B, single card — this is the **tp1
vLLM-model-shim paged harness**, the same family the M8/M9 campaigns measured).
History of THIS instrument: **203.03 ms/tok** (M8 gm84; preserved at
`artifacts/m8_vllm_paged_gm84.history.json`). This is not the CP-TP4 22 ms/tok
number — that belongs to the captured-TP4 8B/TP4 harness (see the leg table).

```bash
cp artifacts/m8_vllm_paged_gm84.json artifacts/m8_vllm_paged_gm84.history.json  # preserve history once
/opt/conda/bin/python tests/m8_vllm_paged.py gm84 --model /private/zenghua/Qwen3-0.6B
```

Expected: `G-M8-4: decode <N> ms/tok` with **N ≤ 203.03 × 1.10** (the M13 gate
rerun measured **163.3 ms/tok**, −19.6% vs history — same I/O, byte-identical
continuation text, `e0_clean: true`). Full-stage sanity variants: `gm81`
(paged==static bitwise), `gm82` (greedy stream vs native torch+HF), `gm83`
(P=4 shared-prefix).
M13 gate evidence: `artifacts/m13/m13_std_naming_gate_20261211/s2_gm84.json`
(supplementary leg; run with `M13_RUN_S2=1 bash tests/run_m13_gate_20261211.sh`).

## Example 3 — not-implemented DECLINE for an unsupported (model, device)

Unsupported pairs are declined at the shim API with the structured
`ShimNotImplemented` — never a vendor crash, never a silent torch fallback.

```bash
/opt/conda/bin/python tests/m13_decline_check.py /tmp/it_s3.json
```

Expected output (abridged):
```
[S3] d1_moe_cpu: ok  {'surface': 'device', 'op': 'cpu', 'reason': "device 'cpu' has no implemented shim surface ..."}
[S3] d2_dense_cpu: ok {'surface': 'device', 'op': 'cpu', ...}
[S3] d3_moe_cuda: ok {'surface': 'moe.router', 'op': 'softmax_topk_route'}
[S3] d4_structured_type: ok {}
M13 DECLINE VERDICT: PASS
```

Python form:
```python
from infinitorch.hf.models import qwen3_moe
model, prov = qwen3_moe.from_modeling_file_moe(hf_file, ckpt_dir, device="cpu")
# -> infinitorch.ni.ShimNotImplemented: [device/cpu] device 'cpu' has no
#    implemented shim surface ... supported devices: mars, cuda
```

MoE models on a SUPPORTED device enumerate their missing kernels the same
structured way (M12): `tests/m12_moe_ni_gate.py` — 5 NI sites
(router / dispatch / combine / grouped GEMMs), ledger at
`INFINITORCH_NI_LEDGER`.

---

## Config quick reference (standard form)

| env | meaning | default |
|---|---|---|
| `INFINITORCH_NI_MODE` | `strict` (raise) / `collect` (raise + ledger; enumeration walkers) | strict |
| `INFINITORCH_NI_LEDGER` | JSONL ledger path for NI throws | unset (no ledger) |
| `INFINITORCH_DEBUG` | per-op debug prints (templates) | unset |
| `INFINITORCH_DEBUG_STEP` | per-layer decode-step debug | unset |
| `INFINITORCH_QKV_FUSE` | fused qkv GEMV in CapturedStaticDecoder (opt-in, 8B bitwise / 0.6B not) | 0 |
| `INFINITORCH_GATE_*` | NI-gate inputs (ART/CKPT_DIR/HF_FILE/DEVICE/SHIM_DIR) | see gate script |
| `INFINITORCH_SHIM_DIR` | shim tree root for the gate | shim-v3 path |

Discipline: measured perf phases never share the host with another measured run;
the NI gate (Example 3) is card-free and can run anytime.
n## Example 4 — the captured_tp ENGINE: the CP captured-TP4 path as an
## underlying engine (M14)

The CP captured-TP4 decode path (graph-captured tensor-parallel decode, the
M11/M11.1 campaign technology) is reachable as an EXPLICIT engine object of
the infinitorch shim — `infinitorch.backends.captured_tp` (legacy import
alias: `backends.cp_tp4`, per the M13 mapping table). It is construction-
scoped, NOT a `generate(backend=...)` kwarg: the CP path changes the
deployment shape (TP4-sharded weights across 4 rank threads, arena sizing,
capture-once warm-up), so attach/warm/generate/stats/release is the
lifecycle. `model.generate()` itself stays untouched.

```python
from infinitorch.backends import captured_tp

engine = captured_tp.attach(hf_dir="/private/zenghua/Qwen3-8B",
                            cards=(4, 5, 6, 7), max_len=8192)
#   attach: declines AT ATTACH (structured ShimNotImplemented, surface=
#   "engine") for MoE x captured_tp, <4 cards, non-dense template,
#   arena overflow; verifies the frozen-module md5, runs the W3 bind audit
#   (AST of the HF modeling file vs the TP4Rank plan) and the W2 sharded-
#   loader check (key parity + per-tensor reconstruction checksum vs the
#   whole checkpoint tensor), then builds the base graphs.

engine.warm(positions=3136)
#   captures the per-(layer, s) attention graphs span by span AHEAD of
#   traffic; re-proves captured-vs-eager bitwise parity + cross-rank votes
#   at that context; fails closed on parity.

out = engine.generate(input_ids, max_new_tokens=128)
#   greedy B=1 served step loop; server-internal accounting
#   (decode_ms_per_tok = rank-0 decode-loop wall / nsteps); declines with a
#   config error if prompt+max_new exceeds the arena.

engine.stats()    # decode p50, votes, parity history, provenance
engine.release()  # free the 4 cards
```

Gate (G-D, M14): the engine over the 5-cell ladder reproduces the M11.1
served column (25.15 / 26.86 / 28.25 / 30.52 / 31.45 ms/tok, +-8% band),
5/5 cells, votes + parity clean, 0 lazy builds. Declines (G-A/G-E) and the
sharded-loader + bind-audit checks (G-B/G-C) pass; the native entry stays
runnable on demand (see the on-demand recipe in the M14 plan: G-F, the
production entry `inference_server.py`, cards 0-3, client-side accounting —
never compared numerically against the engine's server-internal numbers).

Gate driver: `tests/run_m14_gate_20261212.sh` (marker
`M14_CP_BACKEND_GATE_DONE`); engine surface: `tests/m14_gate_engine.py`
(subcommands `declines` / `bind` / `ladder`).

---
