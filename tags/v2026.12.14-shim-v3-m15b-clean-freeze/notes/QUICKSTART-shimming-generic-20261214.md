# QUICK START — the shimming leg (M15 seam): generic captured serving

Updated: 2026-12-14 (GG-M2 landing + serve-surface gate; editorial pass) ·
Host: tj-112 pod, `env_v3.sh` env · Model: Qwen3-8B, TP4 on cards 0–3 ·
Parent doc: **[QUICKSTART-infinitorch.md](QUICKSTART-infinitorch.md)**
(2026-12-11) — the other five surfaces; this doc adds the **sixth**.

**What you get**: Qwen3-8B served through the infinitorch shim at
**17.46 ms/tok** (0.93× the native paged path) with zero capture machinery in
traffic — one `bash` line to serve, one to measure. The naming caveat that
matters: the campaign nickname "shim server / shimming leg" historically
belongs to the BP tests server, which runs NO infinitorch code (parent doc's
warning) — THIS is the leg where infinitorch actually serves. Call it the
**seam leg** when precision matters.

```bash
# one-time shell state every recipe assumes
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
cd /private/zenghua/worktrees-xstream-20261207/shim-v3
```

Prerequisites: cards 0–3 free (`ht-smi` shows no tenants — the drivers'
preflight enforces this fail-closed), `/private/zenghua/Qwen3-8B` checkpoint,
`env_v3.sh` env. Budgets: serve bring-up ≈3 min; one measured observe ≈4 min;
the full ladder ≈3 h.

---

## The surface

InfiniLM's **production entry** (`infinilm/server/inference_server.py`) with
`--model-backend shim`: scheduler/streaming stay native; the model step is
dispatched to the shim engine (`shim_engine.py`) — 4 process workers, cards
0–3, TP4, B=1. The decode step is a **CUDA-graph replay**: 36 one-graph-per-
layer segments (segA → ar_g → segB → ar_g, ARs in-graph on the dedicated
`_AR_GPG`).

Three arms (env-selected, same entry, no code changes):

| arm | env | wall (fid-class, client-side p50) | when to use |
|---|---|---|---|
| **GENERIC** (productive) | `TP_CAPTURE=1 TP_GENERIC=1` | **17.46** (trio ±1.1%) | always, for now — flat across the whole io ladder (128-in: 17.4 at 128/512/1024-out), no coverage cliff |
| per-position captured | `TP_CAPTURE=1` | 14.90 fully covered; **126.52** beyond the cap | rollback / A-B reference only |
| eager | `TP_CAPTURE=0` | 163.81 | parity/control arm |

Anchors: native paged TP4 18.70 (reproduced 2026-12-14; pinned 18.9542, goal
≤ 20.85) · all rows here are the same client-side accounting family, so
within-table deltas are exact; the parent doc's captured_tp ENGINE column
(24.51) is server-internal — cross-column comparisons directional only.

---

## Recipe A — serve (GENERIC arm)

```bash
export INFINILM_MARS_GEMM_BACKEND=infiniops INFINILM_MARS_PAGED_CACHE_BACKEND=native
export HCCL_SOCKET_IFNAME=eth0 INFINILM_SHIM_BACKEND=1 INFINITORCH_SHIM_ROOT=$PWD
export INFINITORCH_M15_INSTANCE=vllm INFINITORCH_M15_E2=0
export PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export INFINITORCH_M15_TP_CAPTURE=1 INFINITORCH_M15_TP_GENERIC=1
IL=/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b/InfiniLM
nohup env /opt/conda/bin/python -u $IL/python/infinilm/server/inference_server.py \
    --model /private/zenghua/Qwen3-8B --device mars --tp 4 --model-backend shim \
    --enable-paged-attn --cache-type paged --num-blocks 128 --block-size 256 \
    --max-batch-size 1 --disable-prefix-caching --ignore-eos \
    --host 127.0.0.1 --port 8894 > /tmp/gg_serve.log 2>&1 &
curl -sf http://127.0.0.1:8894/health && echo READY      # ready in ~3 min
/opt/conda/bin/python tests/leg_stream_probe.py --port 8894 --model qwen3-8b \
  --leg gg_shim_tp4 \
  --dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl \
  --max-tokens 128 --limit 10 --warmup 1
# → ≈17.3–17.6 ms/tok + ##autohelix[gg_shim_tp4_decode_ms_tok=…]
```

**The startup gates** (all four ranks in `/tmp/gg_serve.log` — a missing line
means the arm is not what you think it is):

```
SHIM_TP_RANK_INIT rank=0..3 card=mars:0..3 pool=128x256 weights=399 mode=process
TP_GENERIC rank=N: G-A rope-table assert OK p=0/1/127/255/4096 win=4096
TP_GENERIC rank=N: G-B startup capture done graphs=36 win=4096 wall=0.3s
TP_GENERIC rank=N: G-C probe p=8/96/128 tok_match=True …
TP_GENERIC rank=N: G-C parity probe done matches=3/3
```

then per decode step `TP_GENERIC rank=N: step p=<p> branch=generic tok=<t>`.
G-A hard-fails startup if the generic rope rows are not bitwise the serving
cache rows; G-C hard-fails if <2/3 probe positions match (deterministic
mismatch ⇒ STOP, don't serve).

One-command variant — adds proofs, sanity re-check, the NI-ledger audit
(`diag_ni_rows=0`: the dense serving surface is complete) and the autohelix
request doc:

```bash
INFINITORCH_M15_TP_CAPTURE=1 INFINITORCH_M15_TP_GENERIC=1 \
  bash tests/shim_tp4_observe.sh    # → SHIMTP4_OBSERVE_DONE rc=0, diag_ni_rows=0
```

**Variants (env-only, same entry)**: `TP_GENERIC=0 TP_CAPTURE=1` = the
per-position captured rollback path (tag
`v2026.12.14-shim-v3-m15b-ff-m4-aringraph`; budgets CAP_MAX/TP_LAZY/TP_SWEEP
active again); `TP_CAPTURE=0` = eager. Rollback files preserved:
`shim_engine.py.bak-ggm2` (md5 `280faf8c…`, pre-GG-M2) and
`shim_engine.py.bak-ggm3` (md5 `eb839e7c…`, pre-serve-gate) /
`vllm_compat_il.py.bak-ggserve` (md5 `29d0bcb1…`, pre-serve-gate).
The io-ladder instrument: `tests/gg_ladder_20261214.sh` (12 cells × 3
observes + eager controls; rows in `artifacts/gg/ladder_<date>/rows.jsonl`).

## Recipe B — the HF-bound instance (zero-edit vendoring, TP1 diagnostic)

The same entry binding the REAL transformers file instead of the vendored
copy (parent doc Example 6a) — for checking a modeling-file binding, not for
perf. Verified against the M15 G-B gate script.

```bash
export INFINILM_MARS_GEMM_BACKEND=infiniops INFINILM_MARS_PAGED_CACHE_BACKEND=native
export HCCL_SOCKET_IFNAME=eth0 INFINILM_SHIM_BACKEND=1 INFINITORCH_SHIM_ROOT=$PWD
export INFINITORCH_M15_E2=0 PYTHONUNBUFFERED=1
export INFINITORCH_M15_INSTANCE=hf
# optional: pin the modeling file (default = the installed transformers one)
# export INFINITORCH_M15_HF_MODELING=/opt/conda/lib/python3.10/site-packages/transformers/models/qwen3/modeling_qwen3.py
IL=/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b/InfiniLM
# host-exclusive preflight (instance H = ONE card, TP1):
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null; sleep 5
nohup env /opt/conda/bin/python $IL/python/infinilm/server/inference_server.py \
  --model /private/zenghua/Qwen3-8B --model-backend shim --enable-paged-attn --cache-type paged \
  --num-blocks 128 --block-size 256 --max-batch-size 1 \
  --disable-prefix-caching --ignore-eos \
  --host 127.0.0.1 --port 8895 > /tmp/gb_serve.log 2>&1 &
curl -sf http://127.0.0.1:8895/health && echo READY        # ready in ~2 min
/opt/conda/bin/python tests/leg_stream_probe.py --port 8895 --model qwen3-8b \
  --leg gb_shim_hf \
  --dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl \
  --max-tokens 128 --limit 10 --warmup 1                    # history: 230.09 ms/tok
# gates: "instance H (HF-bound) up <t>s (<N> tensors)" and
#        "ShimInferEngine ready: instance=hf TP=…"
pkill -9 -f inference_server.py   # teardown (latency JSON lands first)
```

What happens: `from_modeling_file` AST-parses the real modeling file, binds
it against the shim template (mismatch fails LOUDLY), builds the ic-native
model — **zero edits**. Trap (M15 finding #3): the bind reads the checkpoint
CONFIG only — weights load explicitly afterwards (`_load_hf_bound`).
Duty split: the TP4 workers (Recipe A) always build the ruleset/vllm face;
the instance switch selects the seam model for TP1 thread mode — instance V
(default) to serve, instance H to audit a binding.

## Recipe C — an unsupported model: the serve-surface decline (Qwen3-MoE 30B)

Point the entry at a model whose surface is not implemented — here
Qwen3-MoE 30B (`model_type=qwen3_moe`, 48 layers × 128 experts) — and the
boot **declines before touching a single byte of weights or card memory**
(0 MiB held for the whole process life), printing WHICH kernels/features are
missing:

```bash
IL=/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b/InfiniLM
nohup env /opt/conda/bin/python $IL/python/infinilm/server/inference_server.py \
  --model /private/zenghua/Qwen3-30B-A3B-Instruct-2507 --model-backend shim --enable-paged-attn --cache-type paged \
  --num-blocks 128 --block-size 256 --max-batch-size 1 \
  --disable-prefix-caching --ignore-eos \
  --host 127.0.0.1 --port 8895 > /tmp/moe_serve.log 2>&1 &
# the server NEVER becomes ready; /tmp/moe_serve.log carries the decline:
```

**THE OUTPUT** (live-recorded 2026-12-14 11:2x +08; artifacts
`artifacts/gg/serve_surface_20261214/`):

```text
SERVE_SURFACE_DECLINE model_type=qwen3_moe ckpt_keys=18867 dense_params=531 unmapped=18480 -> 2 kernels/features not implemented:
  moe.experts/grouped_gemm  hits=18432  hint=bridge loop per expert (correctness-first); grouped-GEMM kernel is the perf follow-up
  moe.router/softmax_topk_route  hits=48  hint=index-sort + segment boundaries on the bridge (correctness-first); fused router kernel later
infinitorch.ni.ShimNotImplemented: [serve/model_type=qwen3_moe] 2 kernels/features not implemented (18480 checkpoint keys unmapped) detail=model_dir=/private/zenghua/Qwen3-30B-A3B-Instruct-2507
ERROR:    Application startup failed. Exiting.
```

Mechanics: the serve-surface gate (`vllm_compat_il.py::
serve_surface_decline`, called from `shim_engine.py` before `set_device` /
pool bind) classifies the checkpoint index against the implemented surface,
records each class to the NI ledger, and raises — fail-closed, never a
silent dense interpretation. Pre-integration, this boot died INSIDE the
weight load with a raw `RuntimeError: unmapped checkpoint keys (18480)…`
after reading 30B shards. Dense 8B regression proof (CPU-only, safe during
measured phases): `tests/gg_serve_surface_check.py` →
`SERVE_SURFACE_CHECK_PASS`. The structured-throw enumeration for the MoE
file itself is the M12 gate (`tests/run_m12_moe_ni_gate_20261211.sh`,
CPU-only — 241 rows in `artifacts/m12/m12_moe_ni_gate_20261211/`); full
end-to-end transcript: [RECIPE-C-FULL-EXAMPLE-20261214.md](RECIPE-C-FULL-EXAMPLE-20261214.md).

## Troubleshooting

| symptom | meaning | first check |
|---|---|---|
| `GPU_BUSY` / preflight exit 1 | another tenant holds a card | `ht-smi` — wait or claim the host; measured phases are host-exclusive |
| `SHIMTP4_NOT_4RANK` | residency/rank proofs failed | server log for the four `SHIM_TP_RANK_INIT` lines; card 4–7 must stay clean |
| server never READY (dense 8B) | startup gate failed | `/tmp/gg_serve.log` for G-A/G-C failures — rope assert or parity probe STOP means do NOT serve |
| `SERVE_SURFACE_DECLINE` at boot | the model's surface is not implemented | the printed class list IS the answer (Recipe C); serve the dense checkpoint |
| `diag_ni_rows > 0` | a structured decline was recorded on the path | read the ledger with `ni.summarize`; diagnostic, never a gate |

---

## What the black box does (GENERIC arm)

At worker init (each rank): build full-range rope tables `[4096, D]` bf16 +
**assert them bitwise equal** to the serving L-ropecache rows; zero the KV
pool (finiteness invariant); warm the generic chain eagerly on the capture
stream; capture **ONE graph per layer** (36 total, AR-in-graph on `_AR_GPG`,
shared pool, 0.3 s); run the parity walk/probe (p=8/96/128 vs the piecewise
eager reference, ~29 s). Per decode step: refresh five device statics
(ids/pos/total/slots/embed), replay the 36 graphs back-to-back (stream
ordering carries the chain — zero eager ARs, zero per-layer syncs), final
norm + logits + argmax. The graphs read the engine-shaped CONTIGUOUS virtual
block table (B=1 campaign truth; a non-contiguous table is logged + falls
back eager — never silently wrong).

Knobs (standard form, all `INFINITORCH_M15_*`):

| env | meaning | default |
|---|---|---|
| `INFINITORCH_M15_TP_CAPTURE` | master gate for any graph replay | 0 |
| `INFINITORCH_M15_TP_GENERIC` | GG-M2 generic policy (requires CAPTURE=1) | 0 |
| `INFINITORCH_M15_TP_GEN_WIN` | generic window W (covers total_kv ≤ W) | 4096 |
| `INFINITORCH_M15_TP_AR_GRAPH` | FF-M4 AR-in-graph (one graph per layer) | 1 |
| `INFINITORCH_M15_TP_CAP_MAX` / `TP_LAZY` / `TP_SWEEP` | per-position budgets (rollback arm only — inert under GENERIC=1) | 64 / 1 / 16 |
| `INFINITORCH_M15_TP_POOL` | KV pool backend under capture (`ic` arena discipline) | torch |
| `INFINITORCH_M15_TP_TIMING` / `TP_PROF` / `TP_PROF_REPLAY` | per-step timing / P3 profiler hooks | 0 |
| `INFINITORCH_NI_LEDGER` | NI ledger path (armed by default in the observe driver) | unset (driver sets it) |

Discipline: measured phases never share the host (driver preflight is
fail-closed: pkill + `ht-smi` tenant check); `_infinicore` is the restored
vendor build — NEVER hand-rebuild (M15 finding #5); model files are never
edited (see vendoring, next).

---

## Vendoring the model.py — rule, diff, and the zero-edit alternative

The serving leg binds a vendored model file:
`vendored_vllm/vllm_qwen3_model_v3.py` (imported by `bind_vendored_model()`
after the harness-side flip `sys.modules["vllm_compat_v3"] = vc_il`). The
rules (M8 discipline; parent doc Example 6; full record
`notes/M8-probe.md`):

1. **Structure frozen** — same classes, names, forward signatures; call sites
   unchanged; services arrive through the facade, not edits.
2. **One import flip** — `import infinitorch as torch` (+ `nn`, `from_torch`);
   `torch as _torch` only for sanctioned bridge math; engine components from
   the `vllm_compat_v3` facade.
3. **Only shape-only hops bridge** — anything outside
   `ni.BRIDGE_SANCTIONED_OPS` raises the structured `ShimNotImplemented`.
4. **Parity before perf** — bitwise parity vs the eager original, then the
   historical anchor. Never edit frozen campaign modules; never let an
   unimplemented op fall back to silent torch math.

**The recorded diff**: the pristine original is kept byte-identical at
`vendored_vllm/qwen3_vllm_orig.py` (vs the installed
`site-packages/vllm/model_executor/models/qwen3.py` v0.30.0: diff EMPTY), so
the full delta is
**[vendored-vllm-qwen3-v3-vs-package.diff](vendored-vllm-qwen3-v3-vs-package.diff)**
(376 lines, 339 → 383). The essence — the flip:

```diff
-import torch
-from vllm.model_executor.layers… import (Attention, QKVParallelLinear, …)
+import torch as _torch  # bridge math only
+import infinitorch as torch          # THE FLIP: module ops dispatch to ic
+from infinitorch import from_torch, nn
+from vllm_compat_v3 import (Attention as AttentionShim, RMSNorm, …)
```

and fused-QKV → HF-named projections (the fused cat/slice produced
deterministic corruption — F-M8-P1-3 — so forward projects q/k/v separately
with clone barriers; `qkv_proj` survives as a property adapter):

```diff
-        self.qkv_proj = QKVParallelLinear(hidden_size, self.head_dim, …)
+        self.q_proj = Linear(…); self.k_proj = Linear(…); self.v_proj = Linear(…)
-        qkv, _ = self.qkv_proj(hidden_states)
-        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
+        q = self.q_proj(hidden_states).to_torch().clone()  # clone barrier
+        k = self.k_proj(hidden_states).to_torch().clone()
+        v = self.v_proj(hidden_states).to_torch().clone()
```

Plus the structural inlines (`Qwen2MLP`, the `Qwen2Model` base →
self-contained `Qwen3Model`) and `@support_torch_compile` dropped (no
torch.compile on the shim path — graph capture happens at the GG layer).
Everything structural — class names, signatures, op order — is identical to
the vllm original, which is what lets the GG captured segments mirror this
file's exact per-layer op order. The zero-edit alternative is Recipe B
(`INSTANCE=hf` binds the installed modeling file directly).

---

## Companion docs

Parent quickstart (the other five surfaces): **notes/QUICKSTART-infinitorch.md** ·
architecture: `notes/ARCH-shim-vs-native-20261211.md` · GG campaign plans:
`profile/PLAN-generic-decode-graph-20261214.md` (§8 = GG-M1 result),
`profile/PLAN-GG-M2-M4-generic-serving-20261214.md`,
`profile/PLAN-GG-serve-surface-decline-20261214.md` · results:
`profile/GG-M2-RESULT-20261214.md`,
`notes/RECIPE-C-FULL-EXAMPLE-20261214.md` · campaign history:
`profile/MILESTONES-shim-tp4-8b-rearm-20261213.md` (FF track: 163.81 eager →
30.49 captured → 14.90 AR-in-graph `surpass_stop`) · M15 seam:
`MILESTONE-M15-SUMMARY-20261212.md` · vendoring record: `notes/M8-probe.md`.
