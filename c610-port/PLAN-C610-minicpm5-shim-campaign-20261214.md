# PLAN 鈥?MiniCPM5-16A3 via the shimming engine on C610 (campaign plan)

Written 2026-12-14 +08 路 Host: c610 (4脳 Denglin ZL340 QUAD, 32 GB) 路
Model: `/home/admin01/models/minicpm5.16a3.v0314` (`model_type=minicpm5_moe`,
16B-total / 3B-active MoE, single-file `pytorch_model.bin`) 路
Stack base: freeze 54c9ea48 + `c610-port-patches/0001..0004` (the C610 port,
hardware-validated same day: Recipe C PASS, Recipe A TP4 GENERIC 10/10 @
184.96 ms/tok). All new work lands as normal git commits on that series 鈥?no raw edits.

Parent docs: QUICKSTART-shimming-generic-20261214.md (recipes A/B/C) 路
M8 vendoring rules (notes/M8-probe.md) 路 the C610 port README
(README-C610-PORT.md).

**Refinement R1 (2026-12-14, user direction) 鈥?pluggable engine support**:
the campaign gains **M3P** (engine plugin seams) between M3 and M4, so the
engine side of model support becomes pluggable. Rationale is M3's own scar
set: teaching the monolithic engine ONE new model cost 11 surgical engine
edits + an env capability flag (`patch-m3.sh` is the evidence) 鈥?every one
of those sites is a seam a plugin descriptor should own. Active state at
refinement time: M1 鉁?LOCKED (native vLLM TP2 116.2 tok/s) 路 M2 鉁?(NI TODO
locked) 路 M3 in progress (TP2 boot GREEN, decode flows, coherence OPEN).
M3 keeps its current working patch shape; M3P runs immediately after M3
exits and BEFORE M4 (see the sequencing note in M4).

**Refinement R2 (2026-12-15, user direction) 鈥?rebase onto the vendor's
M16-DEC state**: the series rebases onto upstream
`v2026.12.15-shim-v3-m16-dec-ni-adapterplan` (commit `f50b1e00`) before
M3P 鈥?six commits past this plan's freeze (`54c9ea48` =
v2026.12.14-shim-v3-m15b-clean-freeze). Upstream meanwhile landed: bs1
batched generic decode graphs (BS-M1 gate PASS 脳2, B=2); the bs1 freeze
reconstruction (InfiniCore `78a7c159` / InfiniLM `aab60461` 鈥?the M15
model_backend seam commit our P9 vendored from tj-112 鈥?become gitlinks;
an InfiniTorch leaf is added at `7bdc4e8`); M16-DEC model-kind
decoupling (InfiniTorch `ea4d1886`, 5 NEW files: `hf/registry.py`,
`dist_plan.py`, `loader_plan.py`, `memory/cache_schema.py`, `moe.py` 鈥?zero edits to existing files); and the NI adapter plan (InfiniTorch
`8ae272b` = `9e906a6` declines + leaf-layout fix: `adapter_plan.py` NEW
torch-free, `ni.py` `ni_raise(attach=)`, `loader_plan.py`
`union_rules()` + structured `[loader/<class>]` decline with quant-scale
detection, `hf/registry.py` plan-attaching declines, 11/11 torch-free
proofs). Pod-only builds (source of record tj-112, not in git):
`shim_engine.py` 鈫?md5 `7be825a0` (loader-gate passes model_dir),
`vendored_vllm/vllm_compat_il.py` 鈫?DEC build `a2de7cfc`, NEW
`vendored_vllm/vllm_qwen3_moe_model_v3.py` (`2a97641a`);
vendored_vllm/* else unchanged; DEC default OFF remains the serving
config. NOT in the tag: the sibling m15b-ff-m4-aringraph line
(`5ecd3d6a`) 鈥?never pin from it. Active state at refinement: M3
coherence CLOSED (P21/P22/P23, commit 0024); the formal gate-checklist
re-run now executes ON the rebased base (M3R) 鈥?one hardware pass
proves the rebase AND completes M3's exit. See M3R below; M3P.1 is
re-scoped to ADOPT the upstream registry.

**What is new ground, said up front**: the seam has never served a MoE 鈥?on tj-112, Qwen3-MoE declines BY DESIGN (Recipe C). MiniCPM5-16A3 is the
first MoE adaptation, so M2/M3 are correctness-first by construction: the
serve-surface gate refuses to boot until every unmapped kernel/feature
class is implemented, and the NI ledger IS the todo list (this machinery
already works on C610 鈥?synthetic qwen3_moe decline reproduced verbatim).

---

## M1 鈥?vLLM TP=4 server adaptation + baseline lock (native, no shim)

Goal: both native legs measured and LOCKED on qy, so the shim leg (M3/M4)
has same-day references.

1. **Checkpoint reshard (prerequisite, blocks everything)**: the checkpoint
   is single-file `pytorch_model.bin` 鈥?the vllm face needs sharded
   safetensors, and the serve-surface gate CONTRACTS on `model.safetensors.index.json`
   (proven live: single-file 鈫?`return []`, no classification). Reshard to
   `<dir>-st/model-0000X-of-0000N.safetensors` + index WITHOUT touching the
   original; per-tensor sha256 manifest (bin vs st) = the fidelity gate.
2. **Native vLLM TP4 leg**: dl-vllm image, flags verbatim from the Nov qy
   harness (bf16, TP4, max-model-len 16384, max-num-seqs 64, gpu-mem-util
   0.90, trust-remote-code 鈥?minicpm5 ships custom code), `DL_DEVICES=0,1,2,3`.
   Sanity + i128-output shape (P64, 128-in/128-out, ignore-eos) with
   `client_bench.py` (already on C610 from the qwen3-8b repro); 2 runs,
   variance gate 卤3%.
3. **LOCK**: `LOCK-c610-minicpm5-native-baseline-<date>.md` 鈥?the native
   vLLM TP4 leg's tok/s + TTFT + env + flags + dlsmi snapshots + client md5
   + autohelix markers (`minicpm5_tp4_vllm_*`). (Native InfiniLM TP4 leg
   SKIPPED per direction 2026-12-14 鈥?the InfiniLM leg is brought up inside
   the M4 campaign instead of being pre-locked here.)

Budget ~half a day. Exit: native vLLM TP4 baseline locked; reshard manifest clean.

**R1-aligned record**: M1 EXITED per the LOCK 鈥?baseline locked at **TP2**
(116.2 tok/s; TP4 blocked by the stock-image kvh<tp qkv-split bug, LOCK 搂2);
the shim leg and M4 pair against TP2 accordingly.

## M2 鈥?shim the adapted vllm model.py 鈫?the NI TODO list

1. **Vendor the model file (M8 rules)**: locate the image's minicpm5 model
   file (vllm 0.21.0, `model_executor/models/minicpm*.py`); keep it
   byte-identical as `vendored_vllm/minicpm5_vllm_orig.py`; write
   `vendored_vllm/vllm_minicpm5_model_v3.py` per the qwen3-v3 template 鈥?   THE FLIP (import infinitorch as torch, facade components), structure
   frozen, dense parts (attn/norm/embed/mlp-shared) ride the proven ruleset,
   **MoE parts deliberately left unimplemented** (structured NI raises only,
   never silent torch math).
2. **Surface classifier**: teach `serve_surface_decline` the minicpm5 key
   map (verify against the resharded index; `mlp.gate.weight` 鈫?router,
   `mlp.experts.*` 鈫?grouped_gemm, `shared_expert.*`/MTP/nextn keys 鈫?their
   own recorded classes).
3. **Boot 鈫?decline 鈫?TODO list**: shim TP4 boot on minicpm5 EXPECTS the
   fail-closed `SERVE_SURFACE_DECLINE` listing every class with hits; NI
   ledger rows = THE TODO LIST. Full transcript 脿 la RECIPE-C-FULL-EXAMPLE +
   ledger JSON into `artifacts/c610/minicpm5/`.
4. **Lock the TODO list** as the M3 work breakdown (class 脳 hits 脳 hint,
   correctness-first order per the gate's own hints).

Budget ~1 day. Exit: TODO list locked; zero silent dense interpretation.

## M3 鈥?implement the TODO list, complete the shimming

One class = one git commit (on the c610-port series), each with its parity
rig, in the gate's own correctness-first order:

1. `moe.router/softmax_topk_route` 鈥?softmax(x@W^T) 鈫?top-k ids + normalized
   weights (bridge math; watch topk capture-safety under dlrt graphs).
2. `moe.dispatch/token_expert_scatter_gather` 鈥?index-sort + segment
   boundaries; weighted combine via `index_add_` scatter-add.
3. `moe.experts/grouped_gemm` 鈥?bridge loop per expert over sorted segments
   (correctness-first; the fused grouped-GEMM kernel is the PERF follow-up,
   recorded, not an M3 gate).
4. minicpm5-specifics: shared expert via the existing dense mlp ruleset;
   any MTP/nextn classes 鈫?decide explicitly (expected: out-of-serve-scope,
   declined by contract).
5. **Parity per class** vs a torch eager MoE reference on the same
   checkpoint (`tests/moe_ref.py`): token-parity gate (G-C style) mandatory;
   logits tolerance recorded (bitwise is not promised for the expert loop 鈥?   accumulation order differs).
6. **Boot gates**: SHIM_TP_RANK_INIT 脳4 (kvh from config), G-A rope assert
   (minicpm5 rope flavor), G-B capture (per-layer graphs, L = config
   layers), G-C parity 3/3, `diag_ni_rows=0` 鈥?the dense serving surface is
   then COMPLETE for minicpm5.

Budget ~2鈥? days (dominated by the parity rigs). Exit: shim TP2 serves
minicpm5 10/10 with all gates green and an empty NI ledger 鈥?**TP2 per the
M1 LOCK deviation** (same-TP pair with the locked 116.2 tok/s native
baseline; TP4 = stretch pending the stock-image qkv-split fix).

**R1 note (2026-12-14)**: M3 lands in its CURRENT patch shape. The open
blocker is vendored-file numerics (coherence), and an engine refactor
mid-debug would multiply the debug surface for zero gain on it 鈥?M3's live
debug cycles (tuple into `.to_torch()`, nonzero column shape, CPU
accumulate buffer) were vendored-file bugs no registry would have caught.
The engine-side generalization is M3P's job, immediately after this exit.

## M3R 鈥?rebase the series onto v2026.12.15-shim-v3-m16-dec-ni-adapterplan (R2)

Goal: M3's fix set + campaign tooling replay on the vendor-current
state, so M3P adopts upstream seams instead of diverging from them and
M4 records numbers on the final engine shape (the R1 rationale, now
enforced by the vendor having moved the engine under us). Budget ~1
day. One commit per resolved conflict cluster; the series stays
byte-verifiable (`git am --keep-cr` + fresh-repo am-verify).

1. **Source the new base** 鈥?assemble the flattened m16 deliverable:
   git-verified leaves (IC `78a7c159` / IL `aab60461` / IT `8ae272b`;
   clone works PC-side, C610 stays offline-tolerant) + the pod-only
   files by md5 pin from the source of record (vendor tracked tarball
   `<TAG>.tracked.tar.gz` + DELIVERY note pattern, or tj-112
   `cptp4-tagstage`): `shim_engine.py` `7be825a0`,
   `vendored_vllm/vllm_compat_il.py` `a2de7cfc`,
   `vendored_vllm/vllm_qwen3_moe_model_v3.py` `2a97641a`, tests/
   `adapter_plan_probe.py` + `adapter_plan_proofs.py` +
   `run_blocked_probe.sh`. Verify EVERY pin against
   SUBMODULES-STATE.md before assembly; the new base commit (new 0001)
   carries the pins in its message. Never assemble from guesses.
2. **IL seam check** 鈥?md5 the new deliverable's InfiniLM against P9's
   tj-112 layer (`base_config` `374487b3d4fe`, `model_runner`
   `7cceef23d8d7`): identical 鈫?P9 folds into the base (the gitlink IS
   the seam state; P9 becomes a recorded no-op); differs 鈫?P9 replays
   unchanged. Either way the seam md5s re-pin in the new base.
3. **Replay 0002..0024** 鈥?`git am --keep-cr`. Expected clean: the
   vendored minicpm5 pair (no upstream counterpart), infinitorch edits
   (upstream touched only `ni.py` among existing files 鈥?   `ni_raise(attach=)` lives in the decline path, our P6b edit in
   SUPPORTED_DEVICES), P6/P6b sites, tooling. Expected conflict
   clusters, one commit each: (a) `shim_engine.py` 鈥?upstream DEC
   build (batched decode graphs + DEC loader-gate + registry seams) vs
   our P6 device-type + M3 surgical edits + P13 flag: re-anchor each
   edit onto the DEC build; (b) `vendored_vllm/vllm_compat_il.py` 鈥?   upstream `a2de7cfc` vs our P6b pool-bind + P23 barrier + ARDBG
   instrumentation; (c) `InfiniTorch/manifest.md5` 鈥?regenerate on the
   merged tree, never hand-patch.
4. **De-dup pass** 鈥?for each M3 engine-edit site, check whether a DEC
   seam now owns it (`hf/registry` model-kind / `loader_plan` key
   grammar / `dist_plan` shard table / `cache_schema`); retire ours
   where upstream owns it (the P13 env flag retires here or at M3P.1,
   whichever lands first 鈥?never a second mechanism). Record the
   site鈫抯eam ledger; it is M3P.1's refreshed evidence.
5. **P23 re-proof** 鈥?the post-AR race is a property of the build's
   sync structure; upstream's aringraph perf work is NOT in this tag.
   Re-run the ARD/coherence cycle to prove the barrier is still needed
   and sufficient on `a2de7cfc`; if the DEC build already syncs, P23
   shrinks to a recorded no-op with evidence. P22 rides in our
   vendored file and is covered by the same cycle.
6. **Hardware certification = M3 formal exit** 鈥?clean boot (no debug
   envs) on the rebased base: SHIM_TP_RANK_INIT 脳2, G-A rope assert,
   G-B capture, G-C parity 3/3, `diag_ni_rows=0`, 10/10 serving, the
   three coherence prompts, determinism across boots. Fallback: if
   breakage is not quickly attributable, M3 exits on the archived m15b
   series first and the m16 port reverts to a scoped M3R with its own
   gate 鈥?the m15b series (0001..0024, AM_24_OK, md5-verified both
   sides) is the rollback of record.

Exit: am-verify green on the full replayed series; all M3 gates green
on the m16 base; conflict + seam-de-dup ledgers staged in the same
commit series.

## M3P 鈥?engine plugin seams: pluggable model support (refinement R1)

Goal: adding the NEXT shim model costs a descriptor + a vendored v3 file 鈥?**zero engine edits**. Two stages, one commit each, each hardware-gated
before the next. Budget ~1.5 days total.

### M3P.1 鈥?adopt the upstream adapter plan (Stage 1, ~half day, one commit) 鈥?re-scoped R2

Upstream landed the registry while M3 debugged (`ea4d1886` + `8ae272b`):
`hf/registry.py` model-kind registry, `loader_plan.py` checkpoint key
grammar (`union_rules()`, structured `[loader/<class>]` declines,
quant-scale detection), `adapter_plan.py` torch-free derive/render/
decline (the decline CARRIES its own work order), `ni.py`
`ni_raise(attach=)`, shim_engine loader-gate passing `model_dir` 鈥?11/11 proofs upstream, live declines self-describing on tj-112. The R1
build-it registry becomes adopt-and-complete:

- register `minicpm5_moe` at the upstream registry seam 鈥?the R1
  `MODEL_PLUGIN` descriptor fields (`config_loader`,
  `surface_classes_implemented`, `loader_plan_builder`, `rope`) map
  onto the upstream schema; the M3 scar set (`bind_vendored_model`
  if/else, 4脳 `Qwen3Config` sites, hardcoded `model_type`) is absorbed
  by the upstream registry lookup;
- retire the P13 env flag `INFINITORCH_SURFACE_MINICPM5_MOE` 鈫?  `surface_classes_implemented` declaration (no env bypass; the P9
  silent-native-fallback hazard class stays dead);
- minicpm5's missing-class decline must carry an `adapter_plan`
  derived from the real checkpoint (the DEC operator goal) 鈥?derive
  and record it;
- dry-run proof: a stub model_type 鈫?structured decline WITH plan,
  zero engine edits (upstream `tests/adapter_plan_proofs.py` is the
  template);
- Regression gate 鈥?behavior preservation is PROVEN, not hoped for:
  surface check v2 (CPU) + Recipe A TP4 re-cert at the 184.9759 ms/tok
  anchor + minicpm5 TP2 boot gates 鈥?ALL must reproduce.

### M3P.2 鈥?facade contracts (Stage 2, ~1 day, one commit) 鈥?unchanged R2

Where the silent wrongness lived, so every future model benefits
(R2 note: none of this is landed upstream 鈥?still ours, and our
upstreamable contribution):

- **Rope registry** keyed by config `rope_type` (theta | longrope | 鈥? with
  a gate-visible rope-table fingerprint: G-A extended so a SHARED wrong
  table becomes detectable (the M3 LongRoPE blindspot 鈥?the facade built
  theta-only rope and G-A passed because both sides shared it).
- **Explicit per-construction TP markers** replace the `TPLinear`
  `_TP_INTER_TOTAL` global sniff (minicpm5's 512-dim experts fell into the
  wrong branch until hand-stamped).
- **Dims convention declared**: TP editions take FULL dims and split
  internally (attention passes LOCAL) 鈫?construct-time assert, not
  folklore.

**Exit**: both regression gates green on the refactored engine; next-model
port = descriptor + vendored file only.

**Honest limits (recorded)**: pluggability removes ENGINE surgery, not
model understanding 鈥?per-model numerics (rope factors, router bias
placement, dtype flow, accumulation order) stay in the vendored file and
keep their per-model parity-oracle requirement.

**Upstream shape (R2 status)**: the R1 note keyed the registry at the IL
`aab60461` model_backend seam slot; the vendor has since landed the
InfiniTorch-side registry + adapter plan themselves (`8ae272b`) 鈥?M3P.1
adopts it (completion of the vendor's direction, not divergence, per
the P9 lesson). M3P.2's facade contracts (rope registry, TP markers,
dims convention) remain unlanded upstream 鈥?they stay our
upstreamable contribution.

## Follow-up 鈥?MoE component library (rule of three; NOT scheduled)

Router flavors / dispatch / expert bridges as shared components (one per
NI-ledger class, each with its parity rig) only when a SECOND MoE model
arrives; minicpm5's vendored file is donor #1. R2 update: donor #2 now
exists upstream 鈥?`infinitorch/moe.py` (bridge-tier MoE math:
HF-parity bitwise eager + capture-safe fixed-slot variant) +
`vendored_vllm/vllm_qwen3_moe_model_v3.py` (`2a97641a`), proven on
tj-112 at DEC-M2 (Qwen3-30B-A3B captured fixed-slot 173.53 鈮?178.73
ms/tok goal). The library seeds from converging minicpm5's expert
bridge (donor #1, P22-scarred) with upstream `moe.py`; adopting the
upstream bridge INTO minicpm5 stays post-M4 (M4 records numbers on the
proven vendored file).

## M4 鈥?campaign: shim vLLM leg vs the native vLLM baseline

**R1 sequencing (2026-12-14)**: M4 runs on the M3P-refactored engine 鈥?the
campaign records the deliverable numbers on the FINAL engine shape, so no
re-run is owed after a later refactor. M3P must not run concurrently with
M4 measured legs (host-exclusive discipline); M4 prep (scripts, client,
matrix staging) may proceed during M3P.

1. **Legs**: (a) native vLLM TP4 (locked in M1) = the reference; (b) shim
   vLLM-vendored (M3) = the deliverable. No InfiniLM leg (dropped per
   direction 2026-12-14, M1 + M4). Same client, same accounting family
   (client-side wall), host-exclusive measured phases 鈥?a same-engine-family
   comparison (vllm vs vllm-vendored-shim), which is also the cleaner delta.
2. **Matrix**: i128-output ladder (128-in 脳 128/512/1024-out, B=1 and P64) +
   mixed-4096 P1/N10 (the house latency-fair default). 3 observes per cell,
   卤3% variance gate per leg; eager arm as control on the shim side.
3. **Records**: per-leg autohelix markers, probe JSONs, server logs, dlsmi;
   matrix + deltas into `LOCK-c610-minicpm5-shim-campaign-<date>.md` + the
   NI-ledger audit (0 rows) attached. Shim vs native ratio = the deliverable
   number (qwen3-8b analog: 0.93脳 native on Mars; on C610 the 8B seam sits
   at ~10.6脳 the Mars anchor 鈥?first-generation, no qy tuning yet).

Budget ~half a day. Exit: LOCK written; both legs' numbers recorded as-is.

---

## Risks (in attack order)

1. **Capture-safety of MoE ops under dlrt graphs** 鈥?index/topk/scatter in
   the per-layer decode graphs; if capture fails, the gate falls back eager
   (logged, never silently wrong) and the perf claim shrinks honestly.
2. **topk / index_add_ on the qy bridge** 鈥?may raise their own NI classes;
   each becomes a TODO row (by design).
3. **minicpm5 config quirks** 鈥?routing flavor (softmax vs sigmoid),
   shared-expert scaling, MTP/nextn predictor layers in the checkpoint;
   surface-classify BEFORE vendoring (M2.2) so surprises are cheap.
4. **Reshard fidelity** 鈥?dtype/shape drift bin鈫抯afetensors; the per-tensor
   sha256 manifest is the gate; original stays read-only.
5. **TP4 engine generality** 鈥?shim_engine reads L/H/KV/HD from config
   (kvh/4 per rank); the 36-graph qwen3 assumption becomes L-graph minicpm5;
   pool sizing from config 鈥?validated at M3 boot gates.
6. **Tenant discipline** 鈥?measured phases stay host-exclusive; the Dec-14
   kill authorization covered that session's stale containers only.
7. **M3P refactor regression (R1)** 鈥?mitigated by the byte-verifiable
   series (`git am --keep-cr` + full-tree equality) and the hardware
   re-cert harness (surface v2 / Recipe A TP4 anchor / minicpm5 TP2
   gates); each stage lands as its own commit, gated before the next.
8. **R2 rebase 鈥?pod sources of record not in git** 鈥?`shim_engine.py`
   `7be825a0` / `vllm_compat_il.py` `a2de7cfc` /
   `vllm_qwen3_moe_model_v3.py` `2a97641a` + the adapter-plan tests
   exist only on tj-112/vendor channels; M3R.1 blocks until obtained.
   The published md5s make the deliverable verifiable on arrival 鈥?   never assemble from guesses (the P9/LOCK pin discipline).
9. **R2 P23 re-proof** 鈥?the AR barrier must re-earn its place on the
   DEC `a2de7cfc` build (upstream's aringraph work is NOT in this
   tag); shipping it unproven risks masking a changed race shape.
10. **R2 gate conflation** 鈥?M3's formal exit evaluated on the rebased
    base conflates rebase regressions with M3 validity; mitigated by
    the bisectable series and the m15b rollback of record (M3R.6
    fallback).
11. **R2 IL/P9 identity** 鈥?the `aab60461` gitlink vs P9's vendored
    tj-112 layer must be md5-verified (M3R.2); a silent mismatch would
    regress the model_backend seam 鈥?the P9 hazard class (silent
    native fallback) reborn.

## Standing rules honored

All changes as commits on the c610-port series (this plan itself = the next
commit); fail-closed declines never bypassed; model files never edited in
place (vendoring only); original checkpoint never mutated; every measured
phase archives server log + probe JSON + dlsmi + env. R1 adds: M3P stages
land one commit each, hardware-gated in sequence; the P13 env flag is
RETIRED by M3P.1, not left standing as a second mechanism.
