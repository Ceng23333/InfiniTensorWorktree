# PLAN — M15b: rerun the refined AutoHelix loop on the shim leg at TP4
# (campaign `shim-tp4-8b` on tj-112 — L-tp4 enabling lever + traceable iterations,
#  baseline = InfiniLM NATIVE paged TP4 production path)

Written: 2026-12-12 23:4x +08 · Host: tj-112 (`dev-zhangbolun-infiniorch202612051535-yklw-pod-0`,
worktree `/private/zenghua/worktrees-xstream-20261207/shim-v3`, 8× Mars X203 — recon 23:43:
all 8 cards idle/Available; `_infinicore` md5 `5a50787a…` restored state verified; `_infinilm`
untouched) · Parent campaigns: `shim-profile-8b` (complete, ledger 2 records) · Operator
direction 2026-12-12 23:42: **rerun the fresh refined loop on the shim leg TP=4; baseline is
the InfiniLM native paged path.** This IS the operator decision the S0 recon surfaced
(`profile/m15_tp4_recon.md`: "L-tp4 … is a PROJECT … surfaced for operator decision") —
approved here as the loop's first iteration, not a backlog item.

**Operator authorization (2026-12-12 23:4x, this session): source editing is EXPLICITLY
approved whenever leverage demands it.** L-tp4 W1–W4 and every subsequent spec-legal
source lever may be edited without pausing for per-edit approval. The authorization is
bound to the verdict discipline, which does not change: `metrics_reject` ⇒ revert +
preserved diff in `levers/`, honest ledger records only for real edit→observe cycles,
fail-closed gates (R-H′ etc.) never weakened to produce a wall number, and the native
baseline family must not move.

## Objective

Make the shim seam leg genuinely serve **TP4** (the deferred M15b `il_engine` lowering +
ruleset sharding rules) as iteration 1 of a fresh AutoHelix loop, then iterate spec-legal
levers under the **refined** contract until the leg reaches the goal or a recorded floor.
The stop rule stays anchored to the **native InfiniLM paged TP4 production path** family.

## Refined loop contract (what changed since `shim-profile-8b` — binding)

1. **Every comparison observe routes through `autohelix_observe` with `baseline_path`** —
   pin + integrity verified first, a `reference` event traced per run, tool-parsed walls
   only. Script-parsed walls are never ledger-citable (the iter-1/2 deviation is closed).
2. **Hard vertex gate** (live in `autohelix-harness` `lib/ledger.js`): every source-lever
   `accept`/`metrics_reject`/`constraint_failed` record carries `vertex` provenance
   (`top_path`, `top_path_status ≠ insufficient_evidence`, `attribution_source`) and
   `lever == vertex.top_path`.
3. **Noise band is MEASURED before verdicts**: ≥3 unchanged-tree tool-routed observes at
   the new TP4 config set the band; a p50 delta inside it is `metrics_reject` (R-E),
   with the paired-A/B option (interleaved arms, ~±0.5% resolution) for sub-noise calls.
4. **Baseline is immutable after pin**: fresh campaign declares its own; changes only via
   traced human-justified override. `autohelix_baseline_reproduce` at campaign start and
   on any suspicion of drift (host move, runtime change).
5. **Fail-closed service gate**: no wall number exists until the leg serves 10/10/0err/
   1280tok from a **genuine 4-rank engine** — no fake sharding, no silent TP1 fallback
   (R-H′ proof below). Failure class = `bugfix`, never a verdict.
6. Facts sync (summaries only, raw hcTracer traces stay host-side) → review page; every
   number on the page comes from staged facts.

## Baseline (declared fresh, campaign `shim-tp4-8b`)

- **Family**: native InfiniLM paged TP4 production path — exact M15 G-R R2′ recipe
  (`tests/native_tp4_observe.sh`: cards 0–3, paged, graphs-ON + tune4, restored runtime).
- **Pin at P0**: `autohelix_baseline_set` → `~/.dsh/profiles/desktop/autohelix/
  shim-tp4-8b/baseline.json`; values = FRESH observe (`native_paged_tp4_decode_ms_tok`),
  expected in the 18.88 ±8% band (prior pin `388fe607…` observed 18.883); `pin_label:
  "infinilm-native-paged-tp4-preloop"`; `tolerance_pct: 8`; recipe = the observe command,
  `timeout_ms ≥ 2400000` (4-rank load).
- **Cross-check**: `autohelix_baseline_reproduce` on the prior campaign's baseline
  (`shim-profile-8b`, integrity `388fe607…`) — same recipe, confirms node state before any
  ratio is trusted.
- **Goal/stop rule**: `shim_tp4_decode_ms_tok` lower, threshold = **fresh native × 1.10**
  (~20.8 if native reproduces). The goal metric is the TP4 shim wall; the baseline VALUES
  snapshot stays the native family anchor (same two-role pattern as the prior campaign).
- Pre-lever iteration deltas for L-tp4 are judged against the **traced shim TP1 reference
  (180.72, the last tool-routed wall of the unchanged tree)**, honestly labeled: L-tp4
  changes the leg's topology (TP1→TP4), so before/after spans a config change.

## Hypothesis map (delta from the pinned H1–H6)

| id | delta for TP4 | status entering the loop |
|---|---|---|
| H4 | **un-blocks** — cross-rank sync/skew becomes measurable per rank | needs-attribution (was blocked-tp4) |
| H7 | **new**: TP4 may initially be SLOWER than TP1 for the shim leg — python op-dispatch duplicates ~4× across ranks while kernel/copy work only shrinks ~4× (server-true TP1 cost is ~60 ms/step op-dispatch-dominated, `m15_pacing_split.json`) | needs-attribution — this is THE L-tp4 outcome question |
| H1 | carries over per-rank (facade op-dispatch) | confirmed at TP1 68.60 ms/tok; re-anchored per rank |
| H5 | carries over; pacing split ports to TP4 (per-rank step wall vs client pacing) | split at TP1: 59.3% server / ≤40.7% client |
| H2/H6 | unchanged — vendor-rebuild gated (WD); diagnostic only | refuted / blocked-vendor-rebuild |
| H3 | carries over; pool-boundary copies now per-rank | confirmed-minor |

The existing diagram (`diagram-shim-leg-tp4-profiling.svg`) is already the TP4 shim-leg
picture; its dashed-rank S0 open question is now resolved by building it — no redraw
needed before review.

## Stages

| # | stage | artifact | notes |
|---|---|---|---|
| P0 | **Preflight + skeleton** | host recon note + local `shim-tp4-8b/baseline.json` | Cards 0–3 idle (ht-smi), runtime md5 `5a50787a…`, native canary import OK. Fresh native TP4 observe → baseline declare+pin (above) + reproduce cross-check of `388fe607…`. Mirror this plan to tj-112 `profile/`. Optional hygiene: facts.js NaN guard (one-line, bundle). |
| P1 | **TP4 shim observe driver** `tests/shim_tp4_observe.sh` | host script | Clone `m15_seam_observe.sh` + `native_tp4_observe.sh` frame: takeover → server with `tensor_parallel_size=4`, `model_backend="shim"`, paged, graphs-off, B=1, prefix-caching off, cards 0–3 → `leg_stream_probe.py` (same client-side family, NEVER compared to captured_tp) → sanity (10/10/0err/1280tok) → emit `##autohelix[shim_tp4_decode_ms_tok=<p50>]` + `diag_tp=4`, `diag_decode_p90_ms`, `diag_prefill_ms_per_tok_mean`. **R-H′ genuine-4-rank proof, all three required, fail-closed**: (a) ht-smi shows resident memory on all of cards 0–3 AND cards 4–7 clean, (b) server log DistConfig/world_size=4, (c) per-rank engine init log lines. Any miss → exit non-zero (`bugfix`), no wall emitted. Expected first runs: FAIL (seam is TP1-only) — that is the loop working, not a blocker. |
| P2 | **L-tp4 — the enabling lever (iteration 1)** | `levers/L-tp4/` diff + ledger record | Pure-python source work; NO runtime `.so` rebuild (the `_infinicore`/`_infinilm` bindings already serve the native TP4 path). Sub-work: **W0** native TP4 mechanism study — how `InferEngine`+`DistConfig` structure TP4 on this stack (process/device topology: one process × 4 devices vs per-rank processes; where HCCL collectives are created; the ruleset/native sharding reference to mirror) — this decides the shim design, ~30 min, BEFORE any edit. **W1** `model_runner.py` shim branch: build `DistConfig(tensor_parallel_size, …)` + TP comm exactly as the native branch does; pass to `ShimInferEngine`. **W2** `shim_engine.py`: rank/world plumbing; per-rank `ic.context.set_device(mars:{rank})` (order-dependent official creation call, M15 lesson); per-rank pool sizing from PagedKVCacheConfig. **W3** ruleset sharding rules (vendored `vllm_compat_il.py` / provider face): shard the E1 bundle weights across ranks mirroring the native TP4 pattern. **W4** shim step loop: insert the collective points the native path uses; keep the coherence sanity (bitwise/same-class check vs TP1 output on a fixed prompt) green. Gate: P1 driver passes all R-H′ proofs + sanity → then measurement stages run. Verdict semantics: `accept` iff genuine-4-rank sanity clean AND wall ≤ traced TP1 ref (TP4 not a regression); `metrics_reject` if served but inside-noise vs TP1; `constraint_failed` (failed_constraint="tp4-regression") if materially worse; before/after per the Baseline section. |
| P3 | **Noise band + TP4 vertex** | `profile/tp4_noise.json`, `profile/m15_tp4_attribution.json` | ≥3 unchanged-tree tool-routed observes → TP4 noise band (expect wider than TP1's ±0.65% — measure, don't assume). Vertex: hcTracer `-t api,stream` across ranks → per-rank phase table mapped onto H1/H3/H4/H5/H7; **per-rank step-count anchor** (3.8 GB cap truncated the TP1 trace at ~507 steps — at TP4 expect per-rank truncation sooner; anchor on the per-layer-per-step kernel per rank). Port `tests/m15_pacing_split.py` to per-rank (server step wall per rank vs client pacing). Resolve every H out of `needs-attribution` BEFORE any further lever verdict (hard gate). |
| P4 | **Lever iterations** | `ledger.jsonl` + `iters.jsonl` | Only after L-tp4 + vertex: `L-ranksync` (trim/overlap cross-rank barriers), `L-stitch` per-rank (facade op-dispatch; TP1 evidence says bounded micro-levers are sub-noise — try only coarse-grained fusions), `L-appbatch`/`L-bridge` (per-rank copy shapes), `L-sched` (pacing, if the TP4 split shows server idle). Each: edit → `autohelix_observe` (`baseline_path`, traced reference) → `autohelix_trace` with full `vertex` provenance, H-id in `reason`, R-E discipline. CONSTRAINT per iteration: the native TP4 reference stays in its band (baseline reproduce on suspicion; it is the pinned baseline). |
| P5 | **Facts + review + close** | local facts tree + `review/index.html` | `autohelix_facts_sync` from tj-112 (`campaign.json`, `iters.jsonl`, `autohelix_request.json`, `baseline.json`, attribution/noise summaries, FINDINGS/STATUS — compact pull policy) → `autohelix_facts_visualize` → FINDINGS-shim-tp4-8b.md + STATUS. |

## Stop arms (any one ends the loop)

1. **surpass_stop** — `shim_tp4_decode_ms_tok ≤ fresh_native × 1.10`: goal met, humans
   decide ship.
2. **Floor arm** — TP4 attribution shows every remaining sink is vendor/structural-gated
   (WD / facade-fusion project) with all spec-legal levers measured sub-noise: recorded
   finding, loop parks with the ledger clean (the `shim-profile-8b` pattern).
3. **Service arm** — L-tp4 honestly cannot make the leg genuinely serve TP4 (W0 study or
   repeated W1–W4 failures): recorded M15b blocker with the exact gap, loop parks; TP1
   stays the served harness.

## Risks

- **R-H′ silent TP1 fallback**: the dominant risk. The three-part proof in P1 is
  fail-closed; never weaken it to get a wall number.
- **R-TP4-noise**: TP4 run variance is unknown; the band is measured in P3 before any
  verdict, and reproduce tolerance stays 8%.
- **R-topology**: if W0 shows the native path needs per-rank processes, the shim seam's
  duck-typed in-process design changes shape — W0 decides before W1 writes code.
- **R-trace-cap**: hcTracer 3.8 GB cap truncates; per-rank step-count anchors only.
- **R-pacing-conflation**: client pacing inflates idle-gap readings (TP1 lesson: 40% of
  the wall); per-rank server-internal pacing probe runs before any L-sched verdict.
- **R-vendor**: no runtime `.so` work in this loop (S4's enum-crossing failure stands;
  kernel-bound/H6 stay WD-gated). `hcGetDevice` churn is vendor-layer — out of lever list.
- **R-native-band**: the native path must not move; its reproduce is the check.
- **R-WD-preempt**: if the WD vendor rebuild lands mid-campaign, H6/H2 diagnostics
  re-activate as plain observes — additive, does not disturb the pinned baseline.

## Execution order

P0 → P1 (expect `bugfix`-class failures) → P2 (W0 → W1–W4 → gate) → P3 → P4 (repeat per
lever) → P5. Baseline reproduce at campaign start and on any drift suspicion. No stage
skips the refined contract's six rules.

## Deliverables

`tests/shim_tp4_observe.sh` · `levers/L-tp4/` (diff + provenance) · fresh pinned
`shim-tp4-8b/baseline.json` (+ trace with `reference` events per observe) ·
`profile/m15_tp4_attribution.json` + `profile/tp4_noise.json` + ported pacing split ·
`ledger.jsonl` (verdicts with vertex provenance) · FINDINGS-shim-tp4-8b.md + STATUS ·
staged facts + review page.

## References

`profile/m15_tp4_recon.md` (S0 verdict — the gap L-tp4 closes) ·
`PLAN-M15-SHIM-PROFILING-AUTOHELIX-20261212.md` (prior campaign, H1–H6 taxonomy +
diagram) · `FINDINGS-shim-profile-8b.md` (TP1 attribution + pacing split + refined
contract origins) · `InfiniOrchestrator/docs/design/autohelix-dsh-harness.md` +
`autohelix-harness/docs/DETAIL.md` (contract) · `tests/native_tp4_observe.sh` (R2′
recipe) · `tests/m15_seam_observe.sh` (driver pattern) ·
`notes/PLAN-M15-il-provider-ruleset-20261212.md` (M15b deferred scope = this plan's scope).
