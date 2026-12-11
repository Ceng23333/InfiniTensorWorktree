# MILESTONE M11 — adapting the production scene (graph-enabled BP-prod TP=4)

Date: 2026-12-10 · Status: **GATE-PASSED · `L-graphfix-on` ACCEPTED (see
`leg-campaign/M11-GRAPHFIX-RESULT.md`): graph-on 28.99 vs graph-off 36.93 ms/tok
(−21.5%) on the native production path at TP=4; bar (≤ VL-TP4 39.27) met with margin.
*(Bar reference corrected by M11.1 on 2026-12-11: 39.27 was the EAGER VL wrapper; graph-enabled
VL-TP4 is 6.82 — see "Baselines" below.)*
Next: `L-ladder-tune` (patch + sweep driver prepared), ship = human.**
Tree: shim-v3 · Production surface: InfiniLM hybrid-graphfix ISO
(`/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix`, same tree
`leg_bp_prod_observe.sh` runs) · Design: `notes/DESIGN-tp4-adaptive-prod-20261210.md` (rev 2)
Numbering: M10 is claimed by the frozen-tag rerun (`v2026.12.10-shim-v3-m10-cptp4`,
label `m10-rerun-20261210-1739`); this milestone is M11.

## Objective

Take the shipped InfiniLM production entry from eager to graph-enabled at TP=4 and tune its
existing bucket policy — **reuse InfiniLM, not harness code** (operator direction, design
rev 2). Closes the F-M9-24 dispatch gap (168.7 launches/tok, 2.44 ms/tok host submit,
`enable_graph=False` by ship default). Levers, in order:

1. `L-graphfix-on` — **two-arm A/B on the InfiniLM native path** (production entry
   `inference_server.py`, hybrid-graphfix ISO tree) at `--tp 4`:
   **Arm A (new baseline)** = shipped defaults, graph OFF; **Arm B (lever)** = identical
   args + `--enable-graph`. Everything else is a shared arg (see contract below) — the
   A/B delta is exactly one flag. Arm A is required because the existing 34.14 reference
   is the shim paged server (`eval_8b_server_infinilm_paged.py`), a different surface
   from the production entry. Knobs: `config/engine_config.py:64`,
   `base_config.py:208,256`, wired at `model_runner.py:155`.
2. `L-ladder-tune` — bucket ladder / step budget / long-prefill threshold envs swept on the
   graph-on arm (`moe_aot_step_token_ladder` powers-of-two through 4096, `llm.py:110`
   step-budget = capture-bucket, `INFINI_LONG_PREFILL_THRESHOLD`).
3. `L-sched-wm` — admission watermarks (shape gate `moe_aot_step_total_allowed` + chunked
   prefill budgets) under concurrent load (P>1).

Ship/retag of the production entry is a **human decision** at every stage.

## Shared-arg contract — InfiniLM native path (both arms; verified against native argparse)

The ONLY difference between Arm A and Arm B is the presence of `--enable-graph`.
Shared env (both arms, byte-identical to the proven `leg_bp_prod_observe.sh` discipline):

```bash
ISO=/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix
export PYTHONPATH=$ISO
export LD_LIBRARY_PATH=$ISO/infinicore/lib:$ISO/infinilm/lib:\
/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree-qwen3-235b/build/prefix/lib:\
/opt/hpcc/lib:/opt/hpcc/htshmem/lib:/opt/hpcc/ompi/lib:/opt/htdriver/lib:/opt/conda/lib
export INFINILM_MARS_GEMM_BACKEND=infiniops
export INFINILM_MARS_PAGED_CACHE_BACKEND=native   # F-M9-8a: REQUIRED for BP paged
export HCCL_SOCKET_IFNAME=eth0
export PYTHONUNBUFFERED=1
```

Shared server invocation (flags verified at `base_config.py:185-256`:

```bash
$PY $ISO/infinilm/server/inference_server.py \
  --model /private/zenghua/Qwen3-8B \
  --device mars \
  --tp 4 \                       # native DistConfig(tp_size) path: devices enumerate 0..3
  --enable-paged-attn --block-size 256 --num-blocks 512 \
  --max-new-tokens 128 --ignore-eos \
  --host 127.0.0.1 --port 8821
# Arm B adds exactly:  --enable-graph   (base_config.py:256, store_true)
```

- Device selection is the native `tp_size` enumeration (DistConfig at
  `distributed/dist_config.py`: `tp_size` XOR `tp_device_ids`, no CLI for ids) → cards
  0–3, deterministic because the gate requires an empty machine before M11 arms run.
  If a future arm needs non-default cards, that is a DistConfig-code change — out of
  M11 scope.
- Shared probe contract (both arms): `tests/leg_stream_probe.py --port $PORT --model
  qwen3-8b --leg <label>` — 10 sequential streaming requests, 128 tok, client-side
  decode accounting, `##autohelix[<LEG>_decode_ms_tok=<p50>]` walls only.
- Takeover discipline per arm: `pkill -9 -f inference_server.py` + `pkill -9 -f
  eval_8b_server` + ht-smi tenant check (fail closed) before server start; TERM+KILL
  tree after probe.
- Row schema per arm: `{arm, enable_graph, leg_label, decode_ms_tok_p50, probe_json,
  server_log, sanity: 10 req / 0 err / exactly 1280 tok}` into
  `artifacts/m9/m11_graphfix_tp4_20261210/results.jsonl`.

## ENTRY GATE — the TP=4 ladder campaign (gating artifact)

Driver: `tests/run_tp4_ladder_20261210.sh` → `artifacts/m9/matrix_tp4_ladder_20261210/`
(started 20:19 +08, 12 cells). M11 work may not begin until all gates pass:

| gate | artifact | pass criterion |
|---|---|---|
| **G1 served ladder** | BP/VL × {in2k, in4k} × {128, 512} rows | 8/8 cells complete, eval exit 0, gen_tokens == 10×max_tokens, decode p50/p90/mean recorded |
| **G2 CP harness output ladder** | gen {32, 64, 256} @ canonical prompt | every cell: runner rc 0, bitwise_vs_eager true, votes_match true, steps == max_new−1 ×4 ranks; frozen-tree cap (`MAXLEN=512`, prompt axis) documented in rows |
| **G3 graph-cost datum** | gen-256 cell | live graphs ≈ 36×260/rank measured; VRAM headroom positive; p50 stable vs gen-32 anchor (22.06–22.36 band); span-stall count recorded — **this sizes `L-graphfix-on` expectations and go/no-go** |
| **G4 VL drift resolution** | ladder in2k_128 vs 19:54 fid128 | VL-TP4 fresh sample adjudicates the +7.5% drift (39.27 vs 36.54): persistent → cite as regime behavior (F-TP4-4 analogue) in all M11 comparisons; transient → note and move on |

In-flight status at doc time (20:32): G1 cells 3 done / 4th running (BP in2k_128 ✔,
VL in2k_128 ✔, BP in2k_512 ✔, VL in2k_512 running); G2–G4 pending. Numbers from in-flight
cells are preliminary, never citable until the campaign completes.

## Baselines M11 must beat (fid128, 19:54 rerun, tj-112)

| leg | ms/tok p50 | note |
|---|---|---|
| BP-TP4 eager (production-ish, paged) | 34.14 | the arm `L-graphfix-on` flips |
| VL-TP4 eager offline wrapper | 39.27 | ⚠ **labelled "compiled graphs" in error** — this number came from `enforce_eager: true` (see correction below) |
| CP-TP4 captured harness | 22.36 (gate) | diagnostic instrument, NOT server-accounted; band 22.06–22.74 |
| tp1 fiducials (accounting differs) | BP 29.07 / VL 28.98 / CP 41.84 | directional context only |

> **Correction (M11.1, 2026-12-11).** The 39.27 reference above was recorded as "VL-TP4
> (compiled graphs, F-M9-25)", but the matrix/rerun VL leg ran the offline wrapper with
> `enforce_eager: true` — its server log has zero graph-capture lines. The graph-enabled
> VL-TP4 measures **6.82 ms/tok at fid128** (5.97–6.82 across the I/O ladder;
> `leg-campaign/M11.1-FAIR-MATRIX-RESULT.md`). So the M11 bar "≤ VL-TP4 39.27" compared
> graph-on BP against an *eager* VL: the −21.5% A/B result stands, but graph-enabled BP is
> ~2.9× slower than graph-enabled VL, not 26% faster. The status line above is left as
> written for the record; its bar is superseded by the M11.1 fair matrix.

## Discipline (unchanged from the campaign)

- Verdict walls exclusively via `##autohelix[...]` observe (leg_stream_probe /
  m9tp4_observe-style drivers); traces are diagnostic-only, never verdicts.
- Parity gates on every config flip: bitwise captured-vs-eager (harness), engine numeric
  checks + sanity tokens (served); independent-workload parity per C2.
- Cross-accounting caveat restated in every result note (server-internal vs client-side
  streaming vs harness per-step; ±5% semantics band).
- Frozen harness tree untouched throughout: `vendored_vllm/m9_tp4_captured.py` md5
  `425aded7…`, baseline integrity `d6b14321…`, tag `v2026.12.10-shim-v3-m10-cptp4`.

## Code adaptation prepared (during gate window; NOT applied)

- `patches/infinilm-aot-ladder-env-20261210.patch` — exposes the AOT step ladder as env
  knobs in the hybrid-graphfix ISO tree (`infinilm/compile/env.py`):
  `INFINI_AOT_STEP_MAX` (shape-gate ceiling) + `INFINI_AOT_STEP_LADDER` (bucket sizes);
  defaults byte-identical when unset; `moe_aot_step_total_allowed` routes through the
  getter; one-time override warning. Built against pristine md5
  `12524535771bf49de327f4f27aa369f7` (verified match); dry-run apply verified; consumers
  are getter-based (`scheduler.py:782,787`) so the env takes effect at runtime.
  **Apply only AFTER the A/B arms land** (Arm A/B must run on the shipped tree) — that is
  the `L-ladder-tune` stage gate.
- `tests/run_m11_ladder_tune_20261210.sh` — stage-3 sweep driver (preconditions: patch
  applied + graphon row present): 5 env-only cells on the graph-on arm — re-anchor,
  ladder trim {512..4096}, ceiling 2048, step budget 4096, budget+long-prefill.

## Non-goals

- No edits to the frozen harness tree (its constraints stay as documented; the harness
  remains the diagnostic instrument).
- No B>1 batched-engine rewrite (engine-rewrite tier is its own future campaign).
- No VL-side changes (VL-prod already carries compiled graphs; per scope).

## Deliverables

1. Ladder campaign RESULT note (gate artifact) + facts staging.
2. `L-graphfix-on` observe rows vs the 34.14/39.27 baselines, parity evidence.
3. Bucket-ladder sweep table (`L-ladder-tune`) incl. in4k_512 non-regression.
4. Load admission table (`L-sched-wm`): throughput/TTFT/errors at P ∈ {4, 8}.
5. M11 RESULT + proposed production entry config diff (env-level) + tag proposal — ship = human.

## References

- `notes/DESIGN-tp4-adaptive-prod-20261210.md` (rev 2, InfiniLM-reuse mapping)
- `notes/LEG-PROD-RESULT.md` (F-M9-24 eager gap, F-M9-25 VL graphs, F-M9-27/28 leg fixes)
- `notes/M9-TP4-RESULT.md` / `M9-TP4-DIST-RESULT.md` / campaign `STATUS.md`
  (cp-tp4-profile-8b, surpass_stop 22.36)
- `leg-campaign/TP4-MATRIX-RERUN-RESULT.md` (3-leg rerun, 19:54)
- Ladder driver `tests/run_tp4_ladder_20261210.sh`; rerun driver
  `tests/run_tp4_matrix_rerun_20261210.sh`
