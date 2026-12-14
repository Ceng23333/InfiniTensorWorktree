# PLAN — M15: InfiniLM engine expansion + the `vllm_compat_il` vendored ruleset
# (the shimming instances hosted BY the production engine — TP1 committed;
#  TP4 via il_engine deferred to M15b)

Written: 2026-12-12 (v5, execution-ready + kickoff staging) · Host: tj-112
Status: **S1–S3 DONE · W0 SPEC CONFIRMED (operator) · E2 EXPOSED + PROVEN ·
BLOCKED at W3 hosting hook** (2026-12-12): S1 first-break PASS (0.6B bitwise;
NI ledger 0 declines) · S2 prototype PASS (8B TP1 both instances sane,
fiducials recorded) · **G-0 formal PASS** rc=0 → `M15_RULESET_DONE` · W0:
interface spec operator-confirmed; **vendor material item (a) DELIVERED** —
the `mha_kvcache` op exposed to python (flash::mha_fwd_kvcache; the op +
pybind bind-header already existed orphaned in the vendor tree; wired
ops.hpp, appended the infinicore.ops wrapper, rebuilt the pybind module
against the existing libinfinicore_runtime.so with g++ — additive-only,
no op-name regressions, .bak-m15e2 rollback kept) and BOUND in the ruleset
(`ILKernelFace.bind_from_pool`, probe-A output bridge, decode-steps only);
A/B vs fallback: v-0 bitwise-equal 64/64, v-1 forks at step 6 (the F-M8-P1-5
bf16 near-tie class — flash vs HF reduction order; recorded, not gated),
H re-run identical. Provenance md5: _infinicore.so
`e4460224113275af5921b2dad8f7fd86` (pre-exposure
`5a50787a09db9603bbf8974c7a37b40d`), runtime lib `843876cc0fcf80a1075dee60b
8253b7f` untouched; artifacts `artifacts/m15/m15_e2_kernel/`.
**BLOCKER RESOLVED — W3′ DELIVERED via route L1 (2026-12-12, operator pick)**:
the vendor stack already ships the hosting seam — `model_runner.py`
`model_backend == "shim"` slots a duck-typed `ShimInferEngine` into the
InferEngine position (M4-S1/W13; "C++ path below stays the default/fallback"),
and the `INFINILM_SHIM_BACKEND=1` processor emits the E1 bundle. W3′ =
`shim-v3/shim_engine.py`: the seam engine at the confirmed spec (ruleset
instance via RulesetProviderFace, gm84 paged pool sized from the engine's
PagedKVCacheConfig, E1 bundle consumed verbatim with the engine-shaped
contiguous virtual table, E2 kernel bound, graphs-off/B=1/TP1). **Seam smoke
PASS** through the production LLM API (`LLM(model_backend="shim",
cache_type="paged", enable_graph=False, enable_prefix_caching=False)`): 8B
fid-class prompts coherent, France marker ✔, kernel-bound (REQUIRE=1),
E2=True. Two integration lessons recorded: ic runtime registration is
order-dependent in host processes — `ic.context.set_device(mars:0)` is the
official creation call; and the adapter now wraps ALL tensors zero-copy via
`_infinicore.from_blob` (probe-A principle, no ic allocation → no
runtime-table dependency). REMAINING for G-A/G-B: fid128 through the OpenAI
server on this seam (the production-API acceptance), the H-instance seam run
(`INFINITORCH_M15_INSTANCE=hf`), G-R campaign rerun on this build, vendor
co-sign + upstream commit of the E2 exposure (ops.hpp / ops/__init__.py /
_infinicore.so, md5s recorded above).
Supersedes: PLAN-M15-vllm-registered-shim-20261212.md (withdrawn) and
PLAN-M15-shim-phases-20261212.md (phases 1–3 SKIPPED per operator direction —
the three-phase shimming ladder is deferred follow-on work, not part of M15).

## Objective

Host the **shimming model instances** directly inside the **InfiniLM production
engine** via a new C++ **`InfiniTorchModelProvider` hook**, with a new vendored
ruleset **`vllm_compat_il`** that resolves the vLLM-shimming instance's engine
assumptions (the B1–B7 blockers from the model-file deep dive). Two instances
hosted on the same provider:

1. **HF-bound instance** — the HF modeling file bound by the shim
   (`from_modeling_file`, provider-ready by construction).
2. **vLLM-shim instance** — `vllm_qwen3_model_v3.py` semantics via the
   `vllm_compat_il` vendored ruleset (zero model-file edits; the rules live
   in the vendored layer per the M8 discipline).

End state: a served leg where BOTH shimming instances run as model definitions
of the production engine — scheduler, paged KV, API server owned by InfiniLM;
forward owned by the shim; **TP1 graphs-off is the committed M15 scope; TP4
is M15b** — and BOTH TP4 legs are M15b gates, not stretch: the HF-bound
instance via the `il_engine` lowering, the vLLM-shim instance via ruleset
sharding rules.

## Non-goals

- NO TP4 work of any kind in M15 — G-C/G-D moved to **M15b** (the `il_engine`
  lowering + ruleset sharding rules; the captured_tp bitwise anchor is the
  M15b cross-check, not an M15 gate).
- NO revival of the 3-phase shimming ladder (HF/vLLM/TP variants outside the
  engine) — deferred follow-on work; its content lives in git history + the
  MANIFEST (R5).
- NO edits to the vendored model file `vllm_qwen3_model_v3.py` — zero
  model-file edits; every vLLM-assumption resolution lives in the vendored
  ruleset layer (the M8 discipline).
- NO changes to the engine's own native model path — `forward_raw` over the
  engine's own model keeps its exact shipped semantics; the provider is
  additive (a second model-definition route), never a fork of the native one.
- No B>1 scheduling, no MoE on the provider path (NI-ledger rows, not
  attempts), no streaming changes.
- No perf tuning: M15 is a hosting milestone. Hosted numbers are recorded in
  their own accounting family; chasing the VL/BP/captured_tp history bands is
  a later, separate decision.

## The enabling insight + why the ruleset closes the blockers

InfiniLM's model state is ALREADY infinicore tensors — the same handle space
as the shim's zero-copy views. The boundary collapses to ONE C++↔Python
crossing per decode step. The model-file deep dive (2026-12-12) enumerated 7
blockers (B1–B7) for the vLLM-shim instance; the vendored ruleset resolves
five of them with existing precedents:

| blocker | `vllm_compat_il` rule | precedent |
|---|---|---|
| B1 attention = host-eager pool views | vendored `PagedAttention` calls **IL python-callable paged-attention kernels** (`mha_kvcache_` branch); `self.attn(q,k,v)` unchanged | gm84 drove the IL paged service from Python; the tests server calls the decode branch directly |
| B2 step-context owned by the driver | **metadata translation adapter**: IL's step metadata (`block_tables, slot_mapping, past/total_kv_lengths, input_offsets, cu_seqlens` — the engine already computes these for its own `forward_raw`) → the `{"slots","table","t0"}` dict | the tests server proves the engine produces exactly this data |
| B3 `vllm_config` constructor contract | config-stub builder (`VllmConfig`/`CacheConfig(paged_service=provider)` from IL config objects) | gm84 harness builds these today |
| B4 weights loader lives in the harness | port `load_model_weights` (HF-name mapping, qkv/gate_up packing) into the ruleset's `load_weights` | mapping proven at 0.6B |
| B5 logits/argmax split | provider accepts the greedy argmax token (gates are top_k=1) | M14 gates run greedy/ignore-eos |
| B6 host-eager regime | **ACCEPTED RESTRICTION — not resolved**: the hosted vLLM-shim instance runs eager-per-step, graphs-off, B=1 (forfeits engine graphs; known cost) | — |
| B7 TP stubs | TP1 in M15 (committed). TP4 = M15b, both instances as gates there: HF-bound via `il_engine` lowering + vLLM-shim via ruleset sharding rules — deferred, not in M15 | M14 _SHARD_PLAN 253/253 (cross-check anchor when M15b runs) |

## Work items

| # | item | notes |
|---|---|---|
| W0 | **P0 vendor design review** (BLOCKING) | `InfiniTorchModelProvider` interface sketch for the InfiniLM team: hook signature (init/step/load_weights/capture_policy), **per-step paged-metadata exposure**, **python-callable paged-attention kernel exposure**, collectives over DistConfig, handle adoption (from-blob if infinicore lacks it), GIL/threading contract (B=1 benign). Deliverable: `notes/M15-provider-interface-sketch.md` + sign-off. The sketch must state the two exposures the ruleset depends on: paged metadata + attention kernels. |
| W1 | **`vllm_compat_il` vendored ruleset** | new ruleset (peer of `vllm_compat_v3`): `PagedAttention` → IL kernels; step-metadata translation adapter; `VllmConfig`/`CacheConfig` stubs from IL config; `load_weights` port; argmax passthrough; regime declaration (graphs-off, B=1, TP1). |
| W2 | **provider prototype OUTSIDE the engine** | both instances on gm84 pieces + IL paged service, TP1: HF-bound instance; vLLM-shim instance via ruleset. Proves all shim-side logic before the C++ hook exists. |
| W3 | **C++ hook implementation** (InfiniLM side) | provider registration, step call with GIL handling, metadata exposure, kernel exposure, handle adoption, collectives exposure over DistConfig. |
| W4 | **`infinitorch.dist`** | `noop` (TP1) — committed in M15. `il_engine` lowering + TP4 = **M15b** (deferred with the TP4 gates — G-C AND G-D, both gates there; G-D adds the ruleset sharding rules). |
| W5 | **gate driver** | `tests/run_m15_gate_20261213.sh`, artifacts `artifacts/m15/`, markers `M15_RULESET_DONE` / `M15_HOSTED_DONE` / `M15_DONE` (TP4 markers belong to M15b), preflight fail-closed, same-day BP-TP1 reference, campaign rerun G-R as a committed stage. |
| W6 | **result note + QUICKSTART row** | `notes/RESULT-M15-il-provider.md`; surface table gains the engine-hosted rows. |

## Execution order — S0–S9 (P0 first; every measured step host-exclusive)

| step | does | exit criterion |
|---|---|---|
| **S0** | **W0 vendor interface sketch + sign-off** (BLOCKING). Write `notes/M15-provider-interface-sketch.md` against the ISO tree. Checklist: hook signature (init / step / load_weights / capture_policy); per-step paged-metadata exposure; python-callable paged-attention kernel exposure (signatures at 8B shapes); collectives over DistConfig; handle adoption (from-blob vs view — W0 decides); GIL/threading contract (B=1 benign); capture_policy semantics for the G-E stretch | sketch states the two exposures (paged metadata + attention kernels); sign-off line (reviewer + date) in the header. No C++ work before this |
| **S1** | **W1 ruleset skeleton + W4 `noop`**: `vendored_vllm/vllm_compat_il.py` boots the `vllm_compat_v3` skeleton (config stubs, core layers, rope, `_scores_out`) with the NEW PagedAttention core; `infinitorch/dist.py` gains `noop` (TP1 identity collectives). 0.6B first-break on gm84 pieces; NI ledger opened | 0.6B tokens sane; ledger closed vs AST inventories |
| **S2** | **W2 provider prototype OUTSIDE the engine**: gm84 pieces + IL paged service host, TP1 — HF-bound instance (`from_modeling_file`) + vLLM-shim instance (ruleset). Metadata adapter, `load_weights` port (8B qkv/gate_up packing), argmax passthrough all proven shim-side; per-request token fiducials recorded to `artifacts/m15/proto_fiducial.json` | both instances sane at 8B TP1 on the prototype |
| **S3** | **G-0 formal gate** (driver stage 1) | PASS → `logs/m15/M15_RULESET_DONE` |
| **S4** | **W3 C++ hook** (InfiniLM side, per the signed sketch): registration, step call with GIL handling, metadata + kernel exposure, handle adoption, collectives exposure | vendor branch builds; provider-registration smoke: engine constructs + ONE step through the provider at 0.6B on the vendor's tests |
| **S5** | **G-A hosted HF-bound instance** (driver stage 2): engine + provider, TP1 graphs-off, fid128 via the production API; same-day BP-TP1 reference run (Recipe B) into the same artifact | rc 0, 10/10, exact tokens (S2 fiducial reproduced), 0 errors; provenance records provider + engine build |
| **S6** | **G-B hosted vLLM-shim instance** (driver stage 3): same engine + provider + ruleset | sanity equal to G-A; S2 fiducial reproduced; the two-instance delta recorded → `logs/m15/M15_HOSTED_DONE` |
| **S7** | **G-R campaign rerun** (driver stage 4, committed): both campaign legs re-served on the FINAL builds, verbatim M14 recipes — R1′ captured_tp CP leg (cards 4-7): fast declines + fid128 ladder cell in-band vs the M11.1 anchor 25.15 ±8%, votes/parity ✔, 0 lazy builds (full 5-cell ladder only on drift, as diagnostics); R2′ native production entry on the provider-hook engine build (cards 0-3, TP4 graph-on + tune4): fid128 probe p50 ≤ 28.99 × 1.10, 10/10, 0 errors, 1280 tok. Phase markers `M15_CPRERUN_DONE` / `M15_NATIVERUN_DONE` sequence the legs | both legs reproduce their own campaign bands → committed |
| **S8** | **stretch — G-E + G-F** (driver stages 5/6): provider-side capture column (HF-bound instance only); 5-cell ladder on the hosted legs | columns + context slope recorded; NOT gating |
| **S9** | **W6 result + lock**: `notes/RESULT-M15-il-provider.md` (numbers only from the gate); QUICKSTART surface-table rows; lock + publish (tag `v2026.12.xx-shim-v3-m15-ilprovider`, name at lock) | final verdict green → `M15_DONE` |

**Sequencing discipline** (M14 pattern, unchanged): the BP-TP1 reference,
the hosted legs and the campaign-rerun legs never share the host with a
measuring phase — the preflight is fail-closed and each stage's marker gates
the next (`M15_RULESET_DONE` before any engine-side build consumes the
ruleset; `M15_HOSTED_DONE` before the rerun legs; inside G-R,
`M15_CPRERUN_DONE` before the native leg; all committed stages green before
the stretch columns are attempted).

## Gate stages

| stage | what | PASS criterion |
|---|---|---|
| **G-0 ruleset bench** (W1+W2, pre-engine) | both instances on the gm84-style prototype, TP1, 0.6B first-break | instances produce sane tokens; NI ledger closed vs AST inventories; parity vs gm84-family ground truth |
| **G-A hosting: HF-bound instance** | engine + provider, TP1 graphs-off, 8B fid128 via the production API | rc 0, 10/10, exact tokens, 0 errors; provenance records provider + engine build; vs same-day BP-TP1 reference |
| **G-B hosting: vLLM-shim instance (ruleset)** | same engine + provider + ruleset, TP1 graphs-off, 8B fid128 | same sanity; parity vs gm84-family; the two hosted instances' delta recorded |
| **G-R campaign rerun** (committed) | both campaign legs re-served on the FINAL builds, verbatim M14 G-D/G-F recipes: R1′ captured_tp (cards 4-7, declines + fid128 cell), R2′ native production entry on the provider-hook build (cards 0-3, TP4 graph-on + tune4, fid128 probe) | R1′ fid128 in-band vs M11.1 25.15 ±8%, votes/parity ✔, 0 lazy builds; R2′ p50 ≤ 28.99 × 1.10, 10/10, 0 errors, 1280 tok — each leg judged in its OWN accounting family, never across |
| ~~G-C TP4~~ | **moved to M15b — a gate there**: HF-bound instance via `il_engine`, DistConfig(tp=4); parity vs captured_tp bitwise anchor; ladder cells sane |
| ~~G-D TP4~~ | **moved to M15b — a gate there too** (same standing as G-C, NOT a stretch): vLLM-shim instance via ruleset sharding rules + `il_engine` collectives; sane tokens + per-rank parity votes (m9ccl pattern); cross-check vs the captured_tp shim-family TP4 anchor recorded (numerical — the vLLM-shim forward path differs from TP4Rank, so bitwise holds only where the paths coincide) |
| **G-E graphs** (stretch) | provider-side capture for the HF-bound instance | graph-on column recorded |
| **G-F ladder** | 5-cell ladder on the hosted legs | context slope recorded; matrix row lands |

## Gate mechanics (driver `tests/run_m15_gate_20261213.sh`)

Layout per the M14 driver: `TAG=m15_il_provider_gate_20261213`,
`MDIR=$S/artifacts/m15/$TAG`, `LDIR=$S/logs/m15/$TAG`, per-stage logs +
`gate_result.json` (one key per stage + `verdict`), NI ledger at
`$MDIR/m15_ni_ledger.jsonl`. Preflight is fail-closed (Recipe C). Markers:
G-0 → `logs/m15/M15_RULESET_DONE` · G-A+G-B → `M15_HOSTED_DONE` · committed
set (G-0, G-A, G-B, G-R) green → `M15_IL_PROVIDER_GATE_DONE rc=0` + `M15_DONE`; any committed
stage FAIL → `M15_IL_PROVIDER_GATE_FAILED rc=1`, exit 1. Stretch stages are
extra JSON columns (`"not_attempted"` when skipped) and never gate the
verdict; TP4 markers do not exist in this driver (M15b owns them — and in
M15b, G-C AND G-D are committed gates: the vLLM-shim TP4 is a gate too, not
a stretch, and gates the M15b verdict alongside G-C).

**Parity / fiducial semantics** (what "exact tokens" means per stage):

- **G-0**: token parity vs the recorded 0.6B gm84 ground truth + AST
  inventories (ledger closure) — the ruleset's own instrument.
- **G-A / G-B**: the hosted instance must reproduce its **S2 prototype
  fiducial** bitwise (per-request token ids, `proto_fiducial.json`) — the
  M15 claim is that hosting changes nothing about the tokens. The same-day
  BP-TP1 reference (G-A) supplies latency context + provenance into the same
  artifact; it is NOT a cross-family numeric gate (the M14 accounting
  lesson, kept).

**Accounting families** (never compared across):

1. gm84-family prototype walls (S1–S3) — own instrument, recorded only.
2. Hosted legs + BP-TP1 reference — client-side streaming probe
   (`tests/leg_stream_probe.py`), the only same-day numeric pair.
3. The G-F ladder lands as the hosted legs' own matrix row (context slope) —
   never merged into the VL/BP/captured_tp history columns.
4. G-R campaign rerun — each leg vs ITS OWN campaign band (captured_tp → the
   M11.1 server-internal column; native → the M11 client-side anchor): same
   leg, same recipe, same accounting family, different day. That is the
   rerun contract; no other cross-family comparison is implied.

## Recipes (host tj-112; env header = the M14 gate header, verbatim)

**A — hosted-leg construction** (the provider replaces the native model
load; TP1, graphs-off):

```python
import infinicore as ic
from infinilm.infer_engine import InferEngine
from infinilm.cache.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig

ENGINE = InferEngine(
    model_path=MODEL_DIR,                    # /private/zenghua/Qwen3-8B
    device=ic.device("mars", 0),             # TP1: one card (pinned, recorded in provenance)
    distributed_config=DistConfig(1),
    cache_config=PagedKVCacheConfig(num_blocks=NB, block_size=256, max_batch_size=1),
    enable_graph_compiling=False,            # B6 accepted restriction (G-E = stretch)
    attention_backend="default",
)
# M14 shape: load_model_state_dict_by_file(ENGINE, MODEL_DIR, dtype=ENGINE.dtype)
# M15 shape: the engine registers the InfiniTorchModelProvider instead —
#   provider.init(...) → provider.load_weights(...) → per-step provider.step().
```

The per-step metadata the engine ALREADY computes for its own `forward_raw`
(the B2 source, proven by the tests server):

```
input_ids, position_ids, past_kv_lengths, total_kv_lengths,
input_offsets, cu_seqlens, block_tables, slot_mapping
   → ruleset adapter → {"slots": [(block, offset) × T],
                        "table": [block ids], "t0": past_len}
```

**B — same-day BP-TP1 reference** (production entry, one card, GRAPHS-OFF to
match the hosted regime; the graph-on column stays the M14 G-F history):

```bash
ISO=/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix
export PYTHONPATH=$ISO   # + the gate header's LD_LIBRARY_PATH / INFINILM_* / HCCL_*
pkill -9 -f inference_server.py 2>/dev/null; sleep 3
env $PY $ISO/infinilm/server/inference_server.py \
  --model /private/zenghua/Qwen3-8B --device mars --tp 1 \
  --enable-paged-attn --block-size 256 --num-blocks 512 \
  --max-new-tokens 128 --ignore-eos \
  --host 127.0.0.1 --port 8822 > "$LDIR/bp_tp1_ref_server.log" 2>&1 &
# ready-wait on /health, then:
LEG_PROBE_OUT=$MDIR/bp_tp1_ref.json $PY tests/leg_stream_probe.py \
  --port 8822 --model qwen3-8b --leg BPprod_tp1_ref \
  --dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl
pkill -9 -f inference_server.py 2>/dev/null
```

**C — preflight (fail-closed, copied from the M14 driver)**:

```bash
pkill -9 -f m11_cp_tp4_server 2>/dev/null; pkill -9 -f eval_8b_server 2>/dev/null
pkill -9 -f inference_server.py 2>/dev/null; pkill -9 -f 'VLLM::' 2>/dev/null; sleep 5
# ht-smi tenant-check retry loop (M14 pattern) — still busy → M15_GPU_BUSY, exit 1
```

**D — campaign rerun (G-R; the M14 gate-stage invocations, verbatim)**:

```bash
# R1' captured_tp leg (cards 4-7) — the M14 G-D invocation on the final shim tree:
$PY tests/m14_gate_engine.py ladder "$MDIR/g_r_cprerun.jsonl" \
  "$MDIR/g_r_cprerun_verdict.json" 2>&1 | tee "$LDIR/g_r_cprerun.log"
#   fid128 cell judged vs the M11.1 anchor 25.15 +-8% (server-internal family);
#   full 5-cell ladder only on drift, as diagnostics
touch logs/m15/M15_CPRERUN_DONE; sleep 3

# R2' native leg (cards 0-3) — the M14 G-F invocation, but pointed at the
# PROVIDER-HOOK engine build (the regression-critical check):
pkill -9 -f inference_server.py 2>/dev/null; sleep 3
export INFINI_MAX_NUM_BATCHED_TOKENS=4096; export INFINI_LONG_PREFILL_THRESHOLD=2048
env $PY $ISO/infinilm/server/inference_server.py \
  --model /private/zenghua/Qwen3-8B --device mars --tp 4 \
  --enable-paged-attn --block-size 256 --num-blocks 512 \
  --max-new-tokens 128 --ignore-eos --enable-graph \
  --host 127.0.0.1 --port 8821 > "$LDIR/g_r_native_server.log" 2>&1 &
# ready-wait on /health, then:
LEG_PROBE_OUT=$MDIR/g_r_native.json $PY tests/leg_stream_probe.py \
  --port 8821 --model qwen3-8b --leg BPprod_m15_rerun \
  --dataset /private/zenghua/evaldata/gsm8k200/default_test.jsonl
touch logs/m15/M15_NATIVERUN_DONE
```
(per-stage env header = the M14 gate driver's corresponding stage block,
copied verbatim; `$ISO` here resolves to the M15 provider-hook build of the
engine — pointing it at the pre-hook tree would defeat the gate.)

## Expectations / risks

- **R1 vendor dependency**: P0/W3 ride the InfiniLM team's review + C++ builds.
  Mitigation: W1/W2 are fully shim-side and de-risk everything first; 0.6B
  first-break for fast ruleset iteration, then 8B.
- **R2 B6 regime**: the hosted vLLM-shim instance runs eager-per-step,
  graphs-off, B=1 — engine graphs forfeited for this instance (known,
  accepted; the HF-bound instance can still attempt provider-side graphs G-E).
- **R3 kernel exposure**: W0 must confirm IL's paged-attention kernels are
  python-callable with the needed signatures (gm84 precedent says yes at
  0.6B scale; 8B TP1 is the proof).
- **R4 TP4 demoted to M15b**: hosting (TP1) is the M15 claim; TP4 adds
  per-rank sharding + collectives insertion + sharded paged attention —
  roughly half the milestone again. Deferred so M15 stays a hosting
  milestone — but both TP4 legs are COMMITTED M15b gates (G-C via
  `il_engine`; G-D via the ruleset sharding rules — the vLLM-shim TP4 is a
  gate too, same standing as G-C, not a recorded deferral). The TP4
  shim-family column already exists (captured_tp) and is the shared
  cross-check anchor.
- **R5 skipped phases**: the 3-phase shimming ladder (HF/vLLM/TP variants
  outside the engine) is deferred follow-on work — its plan content lives in
  git history + the MANIFEST; nothing in M15 depends on it.
- **R6 campaign regression**: the provider-hook engine build is the first
  build change since the M14 anchors were set — G-R exists precisely to gate
  this. If R2′ drifts, the hook build is the first suspect (bisect: rebuild
  the vendor tree without the hook and re-probe); if R1′ drifts, suspect
  env/build first — the M15 shim-side additions (ruleset peer, `dist.py`
  `noop`) are additive and sit off the captured_tp path.

## Deliverables

`vendored_vllm/vllm_compat_il.py` (ruleset) · InfiniLM `InfiniTorchModelProvider`
hook (C++, InfiniLM side) · `infinitorch/dist.py` (`noop` + `il_engine`) ·
provider prototype + gate driver `tests/run_m15_gate_20261213.sh` ·
artifacts `artifacts/m15/` · `notes/RESULT-M15-il-provider.md` ·
`notes/M15-provider-interface-sketch.md` · QUICKSTART surface-table rows ·
lock + publish per house convention (tag `v2026.12.xx-shim-v3-m15-ilprovider`, TBD).

## Naming note (M13 standard form)

`InfiniTorchModelProvider` is the class name of record (operator decision,
2026-12-12): self-describing — a provider of models defined in the
infinitorch torch-semantic surface, hosted by the InfiniLM engine; it names
the torch-semantic side of the wiring model
(`notes/M15-provider-interface-sketch.md`). The draft-era name
`ExternalModelProvider` survives only in pre-rename revisions; no legacy
alias is created — nothing has shipped (the hook is pre-W3). Artifact-level
`il`/`ilprovider` strings (`vllm_compat_il`, `RESULT-M15-il-provider.md`,
the tag) remain: campaign/artifact names, not public API surface (the M13
rule).

## References

`vendored_vllm/vllm_qwen3_model_v3.py` (the B1–B7 deep-dive subject) ·
`vendored_vllm/vllm_compat_v3.py` (the facade being superseded by
`vllm_compat_il` for this leg) · `tests/m8_vllm_paged.py` gm84 (precedent) ·
`tests/eval_8b_server_infinilm_paged.py` decode-only path (the engine's own
per-step metadata surface) · M14 `_SHARD_PLAN` (bitwise-proven shard
semantics) · captured_tp/m9ccl (collective pattern) ·
`notes/ARCH-shim-vs-native-20261211.md`.
