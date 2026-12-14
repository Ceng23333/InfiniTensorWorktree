# PLAN — MiniCPM5-16A3 via the shimming engine on C610 (campaign plan)

Written 2026-12-14 +08 · Host: c610 (4× Denglin ZL340 QUAD, 32 GB) ·
Model: `/home/admin01/models/minicpm5.16a3.v0314` (`model_type=minicpm5_moe`,
16B-total / 3B-active MoE, single-file `pytorch_model.bin`) ·
Stack base: freeze 54c9ea48 + `c610-port-patches/0001..0004` (the C610 port,
hardware-validated same day: Recipe C PASS, Recipe A TP4 GENERIC 10/10 @
184.96 ms/tok). All new work lands as normal git commits on that series —
no raw edits.

Parent docs: QUICKSTART-shimming-generic-20261214.md (recipes A/B/C) ·
M8 vendoring rules (notes/M8-probe.md) · the C610 port README
(README-C610-PORT.md).

**Refinement R1 (2026-12-14, user direction) — pluggable engine support**:
the campaign gains **M3P** (engine plugin seams) between M3 and M4, so the
engine side of model support becomes pluggable. Rationale is M3's own scar
set: teaching the monolithic engine ONE new model cost 11 surgical engine
edits + an env capability flag (`patch-m3.sh` is the evidence) — every one
of those sites is a seam a plugin descriptor should own. Active state at
refinement time: M1 ✓ LOCKED (native vLLM TP2 116.2 tok/s) · M2 ✓ (NI TODO
locked) · M3 in progress (TP2 boot GREEN, decode flows, coherence OPEN).
M3 keeps its current working patch shape; M3P runs immediately after M3
exits and BEFORE M4 (see the sequencing note in M4).

**What is new ground, said up front**: the seam has never served a MoE —
on tj-112, Qwen3-MoE declines BY DESIGN (Recipe C). MiniCPM5-16A3 is the
first MoE adaptation, so M2/M3 are correctness-first by construction: the
serve-surface gate refuses to boot until every unmapped kernel/feature
class is implemented, and the NI ledger IS the todo list (this machinery
already works on C610 — synthetic qwen3_moe decline reproduced verbatim).

---

## M1 — vLLM TP=4 server adaptation + baseline lock (native, no shim)

Goal: both native legs measured and LOCKED on qy, so the shim leg (M3/M4)
has same-day references.

1. **Checkpoint reshard (prerequisite, blocks everything)**: the checkpoint
   is single-file `pytorch_model.bin` — the vllm face needs sharded
   safetensors, and the serve-surface gate CONTRACTS on `model.safetensors.index.json`
   (proven live: single-file → `return []`, no classification). Reshard to
   `<dir>-st/model-0000X-of-0000N.safetensors` + index WITHOUT touching the
   original; per-tensor sha256 manifest (bin vs st) = the fidelity gate.
2. **Native vLLM TP4 leg**: dl-vllm image, flags verbatim from the Nov qy
   harness (bf16, TP4, max-model-len 16384, max-num-seqs 64, gpu-mem-util
   0.90, trust-remote-code — minicpm5 ships custom code), `DL_DEVICES=0,1,2,3`.
   Sanity + i128-output shape (P64, 128-in/128-out, ignore-eos) with
   `client_bench.py` (already on C610 from the qwen3-8b repro); 2 runs,
   variance gate ±3%.
3. **LOCK**: `LOCK-c610-minicpm5-native-baseline-<date>.md` — the native
   vLLM TP4 leg's tok/s + TTFT + env + flags + dlsmi snapshots + client md5
   + autohelix markers (`minicpm5_tp4_vllm_*`). (Native InfiniLM TP4 leg
   SKIPPED per direction 2026-12-14 — the InfiniLM leg is brought up inside
   the M4 campaign instead of being pre-locked here.)

Budget ~half a day. Exit: native vLLM TP4 baseline locked; reshard manifest clean.

**R1-aligned record**: M1 EXITED per the LOCK — baseline locked at **TP2**
(116.2 tok/s; TP4 blocked by the stock-image kvh<tp qkv-split bug, LOCK §2);
the shim leg and M4 pair against TP2 accordingly.

## M2 — shim the adapted vllm model.py → the NI TODO list

1. **Vendor the model file (M8 rules)**: locate the image's minicpm5 model
   file (vllm 0.21.0, `model_executor/models/minicpm*.py`); keep it
   byte-identical as `vendored_vllm/minicpm5_vllm_orig.py`; write
   `vendored_vllm/vllm_minicpm5_model_v3.py` per the qwen3-v3 template —
   THE FLIP (import infinitorch as torch, facade components), structure
   frozen, dense parts (attn/norm/embed/mlp-shared) ride the proven ruleset,
   **MoE parts deliberately left unimplemented** (structured NI raises only,
   never silent torch math).
2. **Surface classifier**: teach `serve_surface_decline` the minicpm5 key
   map (verify against the resharded index; `mlp.gate.weight` → router,
   `mlp.experts.*` → grouped_gemm, `shared_expert.*`/MTP/nextn keys → their
   own recorded classes).
3. **Boot → decline → TODO list**: shim TP4 boot on minicpm5 EXPECTS the
   fail-closed `SERVE_SURFACE_DECLINE` listing every class with hits; NI
   ledger rows = THE TODO LIST. Full transcript à la RECIPE-C-FULL-EXAMPLE +
   ledger JSON into `artifacts/c610/minicpm5/`.
4. **Lock the TODO list** as the M3 work breakdown (class × hits × hint,
   correctness-first order per the gate's own hints).

Budget ~1 day. Exit: TODO list locked; zero silent dense interpretation.

## M3 — implement the TODO list, complete the shimming

One class = one git commit (on the c610-port series), each with its parity
rig, in the gate's own correctness-first order:

1. `moe.router/softmax_topk_route` — softmax(x@W^T) → top-k ids + normalized
   weights (bridge math; watch topk capture-safety under dlrt graphs).
2. `moe.dispatch/token_expert_scatter_gather` — index-sort + segment
   boundaries; weighted combine via `index_add_` scatter-add.
3. `moe.experts/grouped_gemm` — bridge loop per expert over sorted segments
   (correctness-first; the fused grouped-GEMM kernel is the PERF follow-up,
   recorded, not an M3 gate).
4. minicpm5-specifics: shared expert via the existing dense mlp ruleset;
   any MTP/nextn classes → decide explicitly (expected: out-of-serve-scope,
   declined by contract).
5. **Parity per class** vs a torch eager MoE reference on the same
   checkpoint (`tests/moe_ref.py`): token-parity gate (G-C style) mandatory;
   logits tolerance recorded (bitwise is not promised for the expert loop —
   accumulation order differs).
6. **Boot gates**: SHIM_TP_RANK_INIT ×4 (kvh from config), G-A rope assert
   (minicpm5 rope flavor), G-B capture (per-layer graphs, L = config
   layers), G-C parity 3/3, `diag_ni_rows=0` — the dense serving surface is
   then COMPLETE for minicpm5.

Budget ~2–4 days (dominated by the parity rigs). Exit: shim TP2 serves
minicpm5 10/10 with all gates green and an empty NI ledger — **TP2 per the
M1 LOCK deviation** (same-TP pair with the locked 116.2 tok/s native
baseline; TP4 = stretch pending the stock-image qkv-split fix).

**R1 note (2026-12-14)**: M3 lands in its CURRENT patch shape. The open
blocker is vendored-file numerics (coherence), and an engine refactor
mid-debug would multiply the debug surface for zero gain on it — M3's live
debug cycles (tuple into `.to_torch()`, nonzero column shape, CPU
accumulate buffer) were vendored-file bugs no registry would have caught.
The engine-side generalization is M3P's job, immediately after this exit.

## M3P — engine plugin seams: pluggable model support (refinement R1)

Goal: adding the NEXT shim model costs a descriptor + a vendored v3 file —
**zero engine edits**. Two stages, one commit each, each hardware-gated
before the next. Budget ~1.5 days total.

### M3P.1 — model registry (Stage 1, ~half day, one commit)

- `vendored_vllm/shim_model_registry.py`; each vendored v3 file declares a
  `MODEL_PLUGIN` descriptor: `model_type` · `model_cls` · `config_loader` ·
  `surface_classes_implemented` · `loader_plan_builder` · `decode_arms` ·
  `rope` key · optional `surface_key_map`.
- Absorbs the M3 scar set (evidence: `patch-m3.sh`):
  `bind_vendored_model` if/else → registry lookup keyed by
  `hf_config.model_type`; 4× `Qwen3Config` sites → per-plugin
  `config_loader`; 2× hardcoded `model_type` → the registry key; the M12
  dense `_PLAN` → `loader_plan_builder` (MoE layers have no dense sample
  keys); the P13 env flag `INFINITORCH_SURFACE_MINICPM5_MOE` RETIRED →
  `surface_classes_implemented` declaration (no env side channels).
- Fail-closed gets STRONGER: registry miss → structured
  `ShimNotImplemented` decline — the P9 silent-native-fallback hazard
  class stays dead, and no env bypass exists.
- qwen3 + minicpm5_moe registered as the two initial plugins.
- Regression gate — behavior preservation is PROVEN, not hoped for:
  surface check v2 (CPU) + Recipe A TP4 re-cert at the 184.9759 ms/tok
  anchor + minicpm5 TP2 boot gates — ALL must reproduce.
- Dry-run proof of the goal: register a stub model_type → clean
  structured decline with zero engine edits.

### M3P.2 — facade contracts (Stage 2, ~1 day, one commit)

Where the silent wrongness lived, so every future model benefits:

- **Rope registry** keyed by config `rope_type` (theta | longrope | …) with
  a gate-visible rope-table fingerprint: G-A extended so a SHARED wrong
  table becomes detectable (the M3 LongRoPE blindspot — the facade built
  theta-only rope and G-A passed because both sides shared it).
- **Explicit per-construction TP markers** replace the `TPLinear`
  `_TP_INTER_TOTAL` global sniff (minicpm5's 512-dim experts fell into the
  wrong branch until hand-stamped).
- **Dims convention declared**: TP editions take FULL dims and split
  internally (attention passes LOCAL) → construct-time assert, not
  folklore.

**Exit**: both regression gates green on the refactored engine; next-model
port = descriptor + vendored file only.

**Honest limits (recorded)**: pluggability removes ENGINE surgery, not
model understanding — per-model numerics (rope factors, router bias
placement, dtype flow, accumulation order) stay in the vendored file and
keep their per-model parity-oracle requirement.

**Upstream shape**: the registry keys at the upstream `model_backend` seam
slot (IL `aab60461`'s M15 5-file delta) — a completion of the vendor's own
direction, upstreamable as normal commits rather than divergence (the P9
lesson).

## Follow-up — MoE component library (rule of three; NOT scheduled)

Router flavors / dispatch / expert bridges as shared components (one per
NI-ledger class, each with its parity rig) only when a SECOND MoE model
arrives; minicpm5's vendored file is donor #1.

## M4 — campaign: shim vLLM leg vs the native vLLM baseline

**R1 sequencing (2026-12-14)**: M4 runs on the M3P-refactored engine — the
campaign records the deliverable numbers on the FINAL engine shape, so no
re-run is owed after a later refactor. M3P must not run concurrently with
M4 measured legs (host-exclusive discipline); M4 prep (scripts, client,
matrix staging) may proceed during M3P.

1. **Legs**: (a) native vLLM TP4 (locked in M1) = the reference; (b) shim
   vLLM-vendored (M3) = the deliverable. No InfiniLM leg (dropped per
   direction 2026-12-14, M1 + M4). Same client, same accounting family
   (client-side wall), host-exclusive measured phases — a same-engine-family
   comparison (vllm vs vllm-vendored-shim), which is also the cleaner delta.
2. **Matrix**: i128-output ladder (128-in × 128/512/1024-out, B=1 and P64) +
   mixed-4096 P1/N10 (the house latency-fair default). 3 observes per cell,
   ±3% variance gate per leg; eager arm as control on the shim side.
3. **Records**: per-leg autohelix markers, probe JSONs, server logs, dlsmi;
   matrix + deltas into `LOCK-c610-minicpm5-shim-campaign-<date>.md` + the
   NI-ledger audit (0 rows) attached. Shim vs native ratio = the deliverable
   number (qwen3-8b analog: 0.93× native on Mars; on C610 the 8B seam sits
   at ~10.6× the Mars anchor — first-generation, no qy tuning yet).

Budget ~half a day. Exit: LOCK written; both legs' numbers recorded as-is.

---

## Risks (in attack order)

1. **Capture-safety of MoE ops under dlrt graphs** — index/topk/scatter in
   the per-layer decode graphs; if capture fails, the gate falls back eager
   (logged, never silently wrong) and the perf claim shrinks honestly.
2. **topk / index_add_ on the qy bridge** — may raise their own NI classes;
   each becomes a TODO row (by design).
3. **minicpm5 config quirks** — routing flavor (softmax vs sigmoid),
   shared-expert scaling, MTP/nextn predictor layers in the checkpoint;
   surface-classify BEFORE vendoring (M2.2) so surprises are cheap.
4. **Reshard fidelity** — dtype/shape drift bin→safetensors; the per-tensor
   sha256 manifest is the gate; original stays read-only.
5. **TP4 engine generality** — shim_engine reads L/H/KV/HD from config
   (kvh/4 per rank); the 36-graph qwen3 assumption becomes L-graph minicpm5;
   pool sizing from config — validated at M3 boot gates.
6. **Tenant discipline** — measured phases stay host-exclusive; the Dec-14
   kill authorization covered that session's stale containers only.
7. **M3P refactor regression (R1)** — mitigated by the byte-verifiable
   series (`git am --keep-cr` + full-tree equality) and the hardware
   re-cert harness (surface v2 / Recipe A TP4 anchor / minicpm5 TP2
   gates); each stage lands as its own commit, gated before the next.

## Standing rules honored

All changes as commits on the c610-port series (this plan itself = the next
commit); fail-closed declines never bypassed; model files never edited in
place (vendoring only); original checkpoint never mutated; every measured
phase archives server log + probe JSON + dlsmi + env. R1 adds: M3P stages
land one commit each, hardware-gated in sequence; the P13 env flag is
RETIRED by M3P.1, not left standing as a second mechanism.
