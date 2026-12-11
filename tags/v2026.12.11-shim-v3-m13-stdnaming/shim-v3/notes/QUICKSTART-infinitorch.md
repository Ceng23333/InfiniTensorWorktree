# QUICK START — infinitorch shim (three worked examples)

Updated: 2026-12-11 (M13) · Host class: tj cluster pod with the vendored
InfiniCore/InfiniLM trees (`env_v3.sh` provides the env) · Package:
`shim-v3/infinitorch/` (v3 plan-and-execute shim; the HF modeling file is READ,
never executed — semantics live in the plan templates, heavy ops are ic kernels).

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
compiling ON (the productive config). Historical record (M11.1 fair matrix v2):
graph-on **20.06 ms/tok** vs the eager history **34.14 ms/tok** — the graph flip
IS the better perf; the quick start reproduces it.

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

## Example 2 — shim the vLLM model (vendored mars vLLM) at the historical perf

The vendored mars-vLLM shim with compiled graphs (`enforce_eager: false` — the
M11.1 fairness flip). Historical record: **6.82 ms/tok** fid128 (the fastest leg).

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 EVAL_VLLM_LATENCY_OUT=/tmp/it_s2.latency.json \
EVAL_VLLM_ARGS='{"tensor_parallel_size": 4, "dtype": "bfloat16", "enforce_eager": false, "gpu_memory_utilization": 0.85, "max_model_len": 8192}' \
  nohup /opt/conda/bin/python tests/eval_8b_server_vllm.py 8811 > /tmp/it_s2.log 2>&1 &
# wait for "ready in <N>s" (89–178 s: vLLM captures its graphs), then the same
# evalscope call as Example 1 but --model qwen3-8b-matrixVL-tp4, port 8811
pkill -9 -f 'VLLM::'; pkill -9 -f eval_8b_server
```

Expected: `decode_ms_per_tok_p50` ≈ **6.8 ms/tok** (±8% regime), 10/10 requests,
1280 tokens, `vllm_args.enforce_eager: false`.
M13 gate evidence: `.../s2_vl_fid128.latency.json`.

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
