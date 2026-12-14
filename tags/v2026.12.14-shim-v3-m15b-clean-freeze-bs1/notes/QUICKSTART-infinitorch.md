# QUICK START — infinitorch shim (six worked examples + the campaign leg cross)

Updated: 2026-12-11 (M14 editorial pass) · Host class: tj cluster pod with the vendored
InfiniCore/InfiniLM trees (`env_v3.sh` provides the env) · Package:
`shim-v3/infinitorch/` (v3 plan-and-execute shim; the HF modeling file is READ,
never executed — semantics live in the plan templates, heavy ops are ic kernels).
2026-12-14: the SIXTH surface — the M15 seam-hosted shim TP4 serving leg
(`--model-backend shim`), now with generic captured serving — has its own
quickstart: **[QUICKSTART-shimming-generic-20261214.md](QUICKSTART-shimming-generic-20261214.md)**.

**Which surface is which** (five served surfaces — don't mix their histories;
full architecture: `notes/ARCH-shim-vs-native-20261211.md`):

| surface | what it is | infinitorch inside? | script / entry | fid128 decode |
|---|---|---|---|---|
| **BP — InfiniLM paged engine, TESTS server** (campaign "shim server"/"shimming leg" — a misnomer) | InfiniLM `InferEngine` (paged KV, graph compiling) in a test-owned OpenAI shell | **NO** — imports `infinilm` + `infinicore` only | `tests/eval_8b_server_infinilm_paged.py` (Example 1) | 20.06 graph-on / 34.14 eager |
| **IL native — production entry** (M14 primary on-demand leg) | full `inference_server.py`: engine + scheduler + streaming | NO | `$ISO/infinilm/server/inference_server.py` (Example 4) | 28.86 (anchor 28.99) |
| **VL — vLLM graph-on** | the vLLM engine serving Qwen3-8B, compiled graphs | NO | vllm serve / the fair-sweep driver | 6.82 |
| **captured_tp ENGINE** (M14; the campaign CP path as an in-process backend) | frozen `CapturedTP4` per-rank CUDA-graph decoder (`vendored_vllm/m9_tp4_captured.py` + `m9_tp4_model.py`, torch-only — no ic kernels, no vLLM engine), thread per rank, cards 4-7 | the ENGINE OBJECT is infinitorch (`infinitorch/backends/captured_tp.py`); the math module is frozen campaign code | `captured_tp.attach(...)` (Example 5) | 24.51 (M14 rerun) |
| **infinitorch model-file shim instruments** | HF modeling file bound by the shim (no edits), or a foreign engine's model.py with the import flip | YES — this is the shim | `from_modeling_file` / `tests/m8_vllm_paged.py gm84` (Examples 2/6) | gm84: 163.3-203.03 @ 0.6B/TP1 (own instrument, not comparable) |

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

## Perf matrix — the campaign legs crossed (decode ms/tok p50)

Qwen3-8B, host tj-112, evalscope gsm8k200 general_qa, 10 requests, greedy,
P=1, decode ms/tok p50. Sources: the M11.1 served-graph fair matrix
(IL paged tests server + vLLM columns, every leg graph-enabled), the M11
native-entry A/B
anchors, and the M14 gate (captured_tp engine + the native-leg G-F rerun).
The native column was measured across the full ladder on 2026-12-11 20:15
(tests/run_native_column_20261212.sh, one server start, cards 0-3).
Rows are the I/O ladder; fid128 is a ~63-token-prompt cell.

| workload (prompt x gen) | InfiniLM paged engine (tests server, graph-on) | InfiniLM native (production entry) | vLLM (VL graph-on) | captured_tp engine (M14) |
|---|---|---|---|---|
| fid128 (~63 tok x 128) | 20.06 | 28.86 (anchor 28.99 reproduced) | 6.82 | 24.51 |
| in2k_128 (~2506 x 128) | 28.22 | 38.27 | 6.27 | 28.21 |
| in2k_512 (~2506 x 512) | 28.53 | 38.99 | 6.78 | 29.58 |
| in4k_128 (~4936 x 128) | 35.77 | 46.05 | 5.97 | 31.54 |
| in4k_512 (~4936 x 512) | 37.45 | 46.85 | 6.79 | 33.37 |

Readings (from the campaign rows):

- **vLLM graph-on is the fastest leg in every cell** and flat across the
  I/O ladder (-0.5% fid128 -> in4k_512). The IL paged tests server (BP)
  sits 2.9x-6.0x above it; the captured_tp engine sits 3.6x-5.3x above it.
  NOTE: none of these three 8B columns runs infinitorch code — the
  infinitorch 8B surface is the captured_tp engine column; the infinitorch
  HF/vLLM-model shim is measured by the 0.6B gm84 instrument (Example 2).
- **captured_tp vs the IL paged engine (BP graph-on):** slower at
  ~63-token prompts (+22% in the M14 engine rerun), level at 2.5k, faster
  at 4.9k (-14.7% / -16.0% in the M11.1 column) — a per-step cost that
  grows far more slowly with context than the paged path (+86.7% BP vs
  +25.1% CP across the input ladder).
- **InfiniLM native vs the IL paged tests server (native column measured
  2026-12-11 20:15, run_native_column_20261212.sh, tune4 envs, client-side
  accounting):** the production entry is slower than the tests-server
  graph-on config in EVERY cell and scales steeply with context (+62%
  fid128 -> in4k_512) — 1.44x at fid128, 1.25x at 4.9k. Two differences
  explain most of it: the production entry carries the full
  scheduler/streaming stack, and the tests server's numbers come from the
  probe-subtraction accounting (its own eager history was 34.14). The
  fid128 probe (28.86 vs anchor 28.99) reproduces the M11 band — the
  production entry is healthy. Its role is reference anchor + regression
  watch (Example 4), not a perf claim; the tests-server
  better-than-history result (20.06 vs its own eager 34.14) stands.
- **Eager references** (why graphs matter): IL paged tests server eager
  34.14-50.50 across the ladder; vLLM eager 36.30-39.64. Graph flips:
  vLLM -82..-84%, IL tests server -26..-41%.
- **Costs of the captured path:** one-time capture 1616 s for the full
  ladder (per-server-start; 116-693 s per cell warm), 17-24 KB per added
  attention graph, 11.1 GiB used on card 4 at 5.6k positions.

For the architectures behind these columns (diagrams + control-point
table), see `notes/ARCH-shim-vs-native-20261211.md`.

Accounting caveat (M14): IL-tests-server/BP, vLLM, and native-probe numbers come from
host-wall/client-side accounting families; the captured_tp engine column is
server-internal (rank-0 decode-loop wall / nsteps). Within-column deltas
are exact; cross-column comparisons are directional (M11.1 caveats 1-3:
run-regime spread +-3-8%, VL probe term, single cells). The engine column
(M14 rerun) and the M11.1 CP column were measured on different days —
treat +-8% as the reproduction band, not a between-day delta.


## Example 1 — the InfiniLM paged engine in the TESTS server (campaign "BP" leg)

`tests/eval_8b_server_infinilm_paged.py` loads the HF `Qwen3-8B` checkpoint
into **InfiniLM's own `InferEngine`** (paged KV, graph compiling ON — the
productive config) inside a test-owned OpenAI HTTP shell. Historical record
(M11.1 fair matrix v2): graph-on **20.06 ms/tok** vs the eager history
**34.14 ms/tok** — the graph flip IS the better perf; the quick start
reproduces it.

> **Naming warning (read this):** despite the campaign nickname "shim
> server" / "shimming leg" (M13's S1), **no infinitorch code runs on this
> path** — the script imports `infinilm.infer_engine` + `infinicore`
> directly. It is the InfiniLM ENGINE driven through a minimal tests
> harness, a different surface from the production entry (Example 4: full
> `inference_server.py` with scheduler/streaming) and from infinitorch
> itself (Examples 2/5/6). In the perf matrix below this leg is therefore
> labeled "InfiniLM paged engine (tests server)".

**What the black box does (opened):**

- Engine, built ONCE at startup: `InferEngine(model_path, device=mars:0,
  DistConfig(tp), PagedKVCacheConfig(num_blocks, block_size=256,
  max_batch_size), enable_graph_compiling, attention_backend="default")`,
  weights via `load_model_state_dict_by_file`, then a `1+1=` warmup gen
  that drains first-call lazy init.
- HTTP surface: `GET /health`, `POST /v1/chat/completions` and
  `/v1/completions` (greedy only, `top_k=1`; Qwen3 EOS 151645/151643).
  Single-threaded HTTPServer + one lock — the ic device context is
  thread-local, so effective parallelism is 1 even with `EVAL_PAGED_MAX_BATCH>1`
  (F-M9-19a: variable-length traffic cannot be batched without padding
  corruption).
- Accounting (the "probe subtraction" family): per request it runs a
  `max_new_tokens=1` prefill probe, then the full generate;
  `decode ms/tok = (full e2e − probe e2e) / n_gen`, `prefill ms/tok =
  probe e2e / prompt_tokens`. The probe doubles prefill work per request
  (the offline engine API has no per-step timings) — recorded in the
  latency JSON `timing_note`.
- Output: latency JSON at `$EVAL_INFINILM_PAGED_LATENCY_OUT` on SIGTERM /
  exit (request count, decode p50/p90/mean, prefill mean, engine_args —
  including `enable_graph_compiling` — errors, `timing_note`). Teardown
  noise at exit is normal; the JSON lands first.
- `BP_DECODE_ONLY=1` switches to the F-M9-8a decode-only workaround
  (prompt ingested one token per step through `forward_raw`, bypassing the
  broken paged prefill kernel; pathological prefill cost — diagnostic only).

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

Env knobs of the tests server (all optional):

| env | meaning | default |
|---|---|---|
| `BP_TP` / `BP_DEVICE_IDS` | tensor-parallel size / explicit card list | 1 / `range(BP_TP)` |
| `BP_ENABLE_GRAPH` | graph compiling (production-config pass-through; F-M9-24 was hardcoded OFF) | 0 |
| `EVAL_MAX_LEN` / `EVAL_MAX_NEW` | prompt truncation / generation cap (tokens) | 2048 / 512 |
| `EVAL_PAGED_NUM_BLOCKS` / `EVAL_PAGED_BLOCK_SIZE` / `EVAL_PAGED_MAX_BATCH` | paged KV shape | 64 / 256 / 1 |
| `BP_DECODE_ONLY` | F-M9-8a decode-only workaround (diagnostic) | 0 |
| `MODEL_DIR` | HF checkpoint dir | `/private/zenghua/Qwen3-8B` |
| `EVAL_INFINILM_PAGED_LATENCY_OUT` | latency JSON path | `artifacts/m9/es_infinilm_paged_latency.json` |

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

## Example 4 — the InfiniLM NATIVE leg ON DEMAND (the production entry, M14 — the PRIMARY on-demand leg)

This is the production entry `inference_server.py` on the hybrid-graphfix
ISO tree — a DIFFERENT surface from Example 1 (the IL paged tests server) and
from Example 5 (the captured_tp engine): it does not import infinitorch, so
shim code cannot affect it. Two uses: (1) reference anchor — same-day
production-entry comparison for an engine number; (2) regression watch —
one fid128 probe proves the production entry still reproduces its band
after any ISO-tree/env change. Measured phase: host-exclusive, gated by the
markers `logs/m14/M14_CP_PHASE_DONE` / `M14_BPPROD_ON_DEMAND_DONE` (queued
behind any running CP stage, never concurrent).

```bash
ISO=/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix
export PYTHONPATH=$ISO
export LD_LIBRARY_PATH=$ISO/infinicore/lib:$ISO/infinilm/lib:\
/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b/build/prefix/lib:\
/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native   # F-M9-8a: REQUIRED for BP paged
export HCCL_SOCKET_IFNAME=eth0
PY=/opt/conda/bin/python
pkill -9 -f inference_server.py; pkill -9 -f eval_8b_server; sleep 3   # takeover
env $PY $ISO/infinilm/server/inference_server.py \
  --model /private/zenghua/Qwen3-8B --device mars --tp 4 \
  --enable-paged-attn --block-size 256 --num-blocks 512 \
  --max-new-tokens 128 --ignore-eos --enable-graph \
  --host 127.0.0.1 --port 8821 > /tmp/bp_prod_on_demand.log 2>&1 &
# wait for /health, then the M11 probe contract:
$PY tests/leg_stream_probe.py --port 8821 --model qwen3-8b --leg BPprod_on_demand
# verdict wall: ##autohelix[BPprod_on_demand_decode_ms_tok=<p50>]
pkill -9 -f inference_server.py
```

Tune4 envs (M11: the productive flip): `INFINI_MAX_NUM_BATCHED_TOKENS=4096`
+ `INFINI_LONG_PREFILL_THRESHOLD=2048` (graph-on eager 36.93 → graph-on
28.99 → tune4 27.03 ms/tok, client-side streaming accounting via
`leg_stream_probe.py` `##autohelix[...]` walls).

Accounting caveat (M14): this leg is CLIENT-side streaming — a different
accounting family from the captured_tp engine (server-internal,
Example 5). History band: 28.99 graph-on / 27.03 tune4; M14 G-F rerun
measured **27.11 ms/tok** (band ≤ 31.89 = 28.99 × 1.10), 10/10 requests,
0 errors, 1280 tok. Never compare this number numerically against the
engine's server-internal p50s.

---

## Example 5 — the captured_tp ENGINE: the CP captured-TP4 path as an underlying engine (M14)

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

Gate result (M14, 2026-12-11, all six stages PASS on tj-112; tag
`v2026.12.11-shim-v3-m14-cpbackend`, freeze commit `4c4bf71` on
origin/adapt/qwen3-235b-mars): the engine over the 5-cell ladder reproduces
the M11.1 served column within the ±8% band — measured (anchor):

| cell | engine p50 | M11.1 anchor |
|---|---|---|
| fid128 ×128 | 24.51 | 25.15 |
| in2k ×128 | 28.21 | 26.86 |
| in2k ×512 | 29.58 | 28.25 |
| in4k ×128 | 31.54 | 30.52 |
| in4k ×512 | 33.37 | 31.45 |

5/5 cells, votes + parity clean, 0 lazy builds, 201,960 attention graphs
per rank at the 5.6k position with 0 eager fallbacks. G-A/G-E declines
(`engine/moe`, `engine/cards`, `device/cpu`) and the G-B/G-C sharded-loader
+ bind-audit checks pass (0 missing / 0 unexpected keys, 253/253
reconstruction checksums equal). The InfiniLM native entry stays runnable
on demand (G-F: production entry `inference_server.py`, cards 0-3,
client-side accounting — probe p50 27.11 ≤ 31.89 band; never compared
numerically against the engine's server-internal numbers). Attach notes:
one engine per process (F-M9-13 — a second attach declines until
`release()`).

Gate driver: `tests/run_m14_gate_20261212.sh` (marker
`M14_CP_BACKEND_GATE_DONE`); engine surface: `tests/m14_gate_engine.py`
(subcommands `declines` / `bind` / `ladder`); result note:
`notes/RESULT-M14-cpbackend-20261211.md`.

---

## Example 6 — shimming a FOREIGN model.py (the editing recipe)

Two ways a foreign model file meets the shim, depending on what the file is.

### 6a. HF modeling file: NO editing — bind it

The dense entry READS the real HF modeling file, AST-parses its class/op
inventory, binds it against the shim template (mismatch fails LOUDLY), and
builds the ic-native model from the checkpoint config. Your edit count: zero.

```python
from infinitorch.hf.models import qwen3
model, prov = qwen3.from_modeling_file(
    "/opt/conda/lib/python3.10/site-packages/transformers/models/qwen3/modeling_qwen3.py",
    "/private/zenghua/Qwen3-8B", device="cuda")
# prov = {plan_file, plan_sha256, inventory, ops, config_fields}
# unsupported device? structured decline BEFORE any compute (Example 3).
```

### 6b. Foreign ENGINE model.py (vLLM-style): edit the imports + record the sites

For a model.py owned by a foreign engine (vLLM), vendor the file into
`vendored_vllm/` keeping the class structure, names and forward signatures
identical, then apply the minimal edit — the import flip:

```python
# vendored_vllm/vllm_qwen3_model_v3.py (diff vs the engine original):
import torch as _torch            # KEPT: sanctioned bridge math (fp32 softmax/
import torch.nn.functional as _F  #       rope/mask/argmax — deliberate, reported)
import infinitorch as torch       # THE FLIP: module ops now dispatch to ic
from infinitorch import from_torch
from infinitorch import nn
-from vllm.model_executor... import Attention, ...
+from vllm_compat_v3 import Attention as AttentionShim, ...   # shim facade
```

Rules of the edit (the M8 discipline, all recorded in notes/M8-probe.md):

1. **Structure is frozen**: same classes, names, forward signatures. The
   engine-facing call sites (`self.attn(q, k, v)`, layer forwards) stay
   literally unchanged — services (e.g. the paged-attention step context)
   are delivered through a facade (`vllm_compat_v3`) or a service singleton,
   not by editing call sites.
2. **Only shape-only hops are bridged**: ops the ic view cannot express
   (fused-qkv split, head views) go through the zero-copy bridge
   (`from_torch`) — a view, not a copy.
3. **Every non-ic op must be one of the sanctioned bridge ops**
   (`ni.BRIDGE_SANCTIONED_OPS`); anything else raises the structured
   ShimNotImplemented — run once in collect mode with
   `INFINITORCH_NI_LEDGER=<path>` and the ledger enumerates the complete
   missing surface of YOUR file (Example 3 discipline applied to a foreign
   file).
4. **Prove parity before quoting perf**: byte/level parity vs the eager
   original on the same I/O, then the historical anchor (Example 2: the
   shimmed vLLM qwen3 model.py reproduces the M8 gm84 datum).

Drive it with the Example 2 instrument (`python tests/m8_vllm_paged.py
gm84 --model /private/zenghua/Qwen3-0.6B`); the history/anchor numbers live
there — do not restate them per file.

Edit-count summary: 6a = zero edits (bind, do not modify); 6b = one import
flip + facade wiring + recorded bridge hops. What you must NEVER do: edit
the frozen campaign modules (m10-m12 rule) or let an unimplemented op fall
back to silent torch math (the v0 sin ni.py exists to prevent).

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

Companion docs: `notes/ARCH-shim-vs-native-20261211.md` (+ `.html`, diagrams)
· `notes/RESULT-M14-cpbackend-20261211.md` · M11.1 fair-matrix result ·
`notes/M8-probe.md` (model.py shim rules) · the M14 plan (on-demand protocol).
