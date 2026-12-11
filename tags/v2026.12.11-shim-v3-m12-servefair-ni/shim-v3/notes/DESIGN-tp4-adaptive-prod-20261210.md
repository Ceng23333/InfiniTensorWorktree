# DESIGN — adaptive graph/capacity policy for production: REUSE INFINILM
2026-12-10 · tree shim-v3 · frozen lever `vendored_vllm/m9_tp4_captured.py` md5 `425aded7…`
Rev 2 (supersedes the harness-centric rev 1): per operator direction, the production graph
bucket policy is carried by **InfiniLM's own engine** (`enable_graph` + scheduler buckets +
AOT step ladder), NOT by porting captured-harness code. The CP-TP4 harness stays a
diagnostic instrument. Nothing here is implemented on the frozen tree.

## 0. Why reuse InfiniLM (the decisive evidence)

- **F-M9-24 (LEG-PROD-RESULT)**: the shipped BP-prod production entry runs eager —
  `enable_graph=False` (engine_config.py:64), 168.7 launches/tok + 2.44 ms/tok
  host_launch_submit ≈ 3× VL-prod's 91.8 — a launch/dispatch gap of the same magnitude as
  the BP-vs-VL prod gap (28.24 vs 13.29 ms/tok at tp1). Flipping InfiniLM's own graph
  engine on is the lever that closes a *known, measured* gap; porting harness capture
  code would re-earn evidence the engine already has machinery for.
- **The bucket policy already exists in InfiniLM** (verified on host):
  - `llm/scheduler.py:33-42` `_padded_bucket(total_q)` — prefill packs padded to
    power-of-two buckets 512..8192;
  - `compile/env.py` `moe_aot_step_token_ladder()` — "MoE/piecewise AOT bucket sizes
    (powers of two through 4096)", `moe_aot_step_max_tokens()` = shape-gate ceiling,
    `moe_aot_step_total_allowed(total)` = "runtime pads up to a bucket";
  - `llm/llm.py:110` — "step budget = capture bucket (e.g. 512)" — decode step budget is
    already tied to the capture bucket;
  - `config/engine_config.py:35,64` — `enable_graph` flag; `model_runner.py:155` wires it
    into `enable_graph_compiling`;
  - `compile/env.py` `INFINI_LONG_PREFILL_THRESHOLD` / chunked prefill via
    `max_num_batched_tokens()` — the input-length admission path.
- **Paged KV is already production-grade there** (`INFINILM_MARS_PAGED_CACHE_BACKEND=native`,
  required by F-M9-8a) — the capacity axis is the engine's day job, not a harness port.
- The CP-TP4 captured harness (per-position graphs, `MAXLEN=512` arena, `_GAT_SPAN=65`)
  was the *instrument* that proved host-dispatch elimination is worth ~7.4× (154.6→22.36
  ms/tok). Instruments inform levers; they don't become the serving stack.

## 1. Mapping: harness concept → InfiniLM production mechanism

| design need (rev-1 "S" items) | InfiniLM existing carrier | knob / site |
|---|---|---|
| bucketed capture (144-vs-18k graphs idea) | engine graph compiling with AOT/step ladder; padding to buckets is built-in | `enable_graph=True`; `moe_aot_step_token_ladder()`; `_padded_bucket()` |
| startup pre-build envelope | graph compile at engine init via model_runner | `enable_graph_compiling=config.enable_graph` (model_runner.py:155) |
| capture pacing / no TTFT cliff | step budget sized to capture bucket | `llm.py:110` step-budget = capture-bucket coupling |
| long-input admission | shape-gate ceiling + chunked prefill | `moe_aot_step_total_allowed()`; `INFINI_LONG_PREFILL_THRESHOLD`; `max_num_batched_tokens()` |
| capacity watermarks | paged cache pool + scheduler | `INFINILM_MARS_PAGED_CACHE_BACKEND=native`; scheduler buckets 512..8192 |
| parity gates (bitwise/votes) | keep campaign gates as acceptance for every config flip | C2-style independent workload; engine numeric checks |

What has NO InfiniLM counterpart yet (harness-only, stays diagnostic): per-(layer,s)
replay of an eager attention segment, capture-corruption validation ladder, cross-rank
vote matching at TP=4 harness level. These validated the *economics*; the engine carries
the *mechanism*.

## 2. The production scene at TP=4

Production stack = the shipped entry, tuned arm by env only:

- server: `inference_server.py` (FastAPI + AsyncLLMEngine in-process), hybrid-graphfix
  ISO tree `/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix`
  (same tree `leg_bp_prod_observe.sh` runs);
- TP=4: same device wiring as the matrix BP-TP4 cells (`BP_TP=4 BP_DEVICE_IDS=0-3`);
- paged cache native ON; `enable_graph=True` (the one flip); bucket ladder inherited.

References to beat (fid128, 19:54 rerun): BP-TP4 eager **34.14** ms/tok, VL-TP4 **39.27**;
VL-prod already runs compiled graphs (F-M9-25) — so the honest production bar for
graph-enabled BP-TP4 is **≤ VL-TP4**, i.e. remove F-M9-24's dispatch gap without losing
the paged-cache properties that made BP the strongest TP4 reference.

## 3. Staged promotion (autohelix discipline, one lever per stage)

| stage | lever | change | primary gate |
|---|---|---|---|
| 1 | — | (I/O ladder, running) characterize envelope + gen-256 graph-cost datum | bitwise/votes + sanity tokens |
| 2 | `L-graphfix-on` | `enable_graph=True` on BP-prod TP4 production entry; measure fid128 + one ladder cell | wall vs 34.14/39.27; parity + sanity tokens; F-M9-24 gap closes |
| 3 | `L-ladder-tune` | bucket ladder / step-budget envs (AOT ladder, long-prefill threshold) swept on the graph-on arm | p50 + TTFT distribution, no regression at in4k_512 |
| 4 | `L-sched-wm` | admission watermarks (bucket-gate + chunked prefill budgets) under load (P>1) | throughput/TTFT under concurrent load, 0 errors |
| 5 | human ship | retag production entry | review states harness-vs-served accounting explicitly |

Discipline carried over from the CP campaign: every stage observes through
`##autohelix[...]` walls only (leg_stream_probe / m9tp4_observe analogues), traces are
diagnostic-only, ship/retag is a human decision.

## 4. Relation to the frozen harness tree

Unchanged and untouched: `vendored_vllm/m9_tp4_captured.py` md5 `425aded7…`, baseline
integrity `d6b14321…`, tag `v2026.12.10-shim-v3-m10-cptp4`. The harness column of any
future matrix keeps its `MAXLEN=512` envelope note (see I/O ladder). InfiniLM-side levers
land in the hybrid-graphfix ISO tree / engine config — a different, unpinned-by-this-
campaign surface, promoted on its own evidence.

## 5. Summary

Production graph bucket policy = **flip `enable_graph` on InfiniLM's own engine and tune
its existing bucket ladder** — prefill `_padded_bucket`, AOT step ladder through 4096,
step budget = capture bucket, shape-gate admission — under the same observe/parity
discipline the campaign used. The captured harness proved host-dispatch elimination is
worth ~7.4× and stays as the diagnostic instrument; the engine, which already owns paged
KV, bucket padding, and the production entry, carries the mechanism. First concrete
experiment: `L-graphfix-on` — one env flip on the TP=4 production entry, measured against
the 34.14 / 39.27 references with parity gates.
