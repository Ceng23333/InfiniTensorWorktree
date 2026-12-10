# PLAN — CP-leg profiling + optimization campaign via AutoHelix (2026-12-09, for a fresh session)

> Executor: a FRESH DSH session (started after the P-parallel campaign drains).
> Target: the CP leg — shim **captured paged decoder** (`vendored_vllm/m9_captured_paged.py`
> + `tests/m9_captured_paged.py`), Qwen3-8B, tj-112.
> Baseline to beat: **41.84 ms/tok decode p50** (P=1, 10 req × 128 tok; fiducials:
> VL 28.98, BP-native-fixed 29.07 — CP is 1.45× behind both, with a known cost map).
> Host session: this plan assumes ssh tj-112 from the DSH workspace; every AutoHelix
> command string is ssh-wrapped.

## 0. Fresh-session bootstrap (read this first)

1. Load skills: `autohelix-campaign-operator`, `autohelix-protocol-reference`,
   `autohelix-source-engineer`; at campaign end `autohelix-facts-review`.
2. Read, in order: this file, `notes/M9-P3-RESULT.md` (CP cost map + F-M9-1..7),
   `notes/EVALSCOPE-PAGED-8B-20261209.md` (fiducials + TP4 arms), and the takeover
   rule: `pkill -9 -f eval_8b_server` + check `ps aux | grep m9` before any GPU work —
   the orphan-class incidents (F-M9-8d, the VLLM:: workers) are documented twice.
3. Host discipline: CP runs on **card 0**; cards 4–7 only if no TP4 work is active
   (check `ps aux | grep -E 'm9_tp4|m9dist|eval_8b_server'` first). Results-before-exit
   discipline (teardown noise is normal). Env always:
   `INFINILM_MARS_GEMM_BACKEND=infiniops`, `M9_IC_GEMM=1`, `HCCL_SOCKET_IFNAME=eth0`
   (harmless on TP1), `V=/private/zenghua/worktrees-xstream-20261207/shim-v3`.

## 1. Pre-campaign build (iteration 0 — before any lever)

The AutoHelix parse contract (`##autohelix[name=number]`, one line per accepted
metric) requires an observe probe that does not exist yet. Build it first:

**`tests/m9cp_observe.py`** — one-shot CP timing harness:
- Build the CP decoder exactly as the gm81→perf stages do (`build_all` +
  `load_model_weights` + `CapturedPagedDecoder.capture()`), then run the fixed
  fiducial workload: 10 sequential requests, 626-token shared-prefix shape,
  128 new tokens each (identical to `m9cap_perf` so numbers are comparable).
- Emit EXACTLY these lines on stdout:
  ```
  ##autohelix[cp_decode_ms_tok=<p50 of per-request decode ms/tok>]
  ```
  Optional diagnostic lines (prefixed `diag_` — NOT in metrics[].values, so
  acceptance ignores them): `diag_attn_eager_ms`, `diag_append_ms`,
  `diag_gather_ms`, `diag_sync_ms`, `diag_replay_ms`, `diag_stitch_ms`,
  `diag_occupancy`.
- Also write `profile/autohelix_request.json`: ranked per-phase cost breakdown
  of ONE decode step (the lever-evidence file the loop invariant requires).
- Print `READY` at the end; exit 0 only if all lines emitted.
- Validation: run once, confirm `autohelix_observe` classifies it `trace`
  (not `parse_fix`/`bugfix`) before pinning anything.

Expected observe wall time: ~6–9 min (load + capture + workload). Set observe
`timeout` ≥ 1200 s everywhere.

## 1.5 PROFILING VERTEX — hcTracer + InfiniProfiler attribution (mandatory, M7 methodology)

Python phase timers (§1 `diag_*`) attribute cost to *shim phases* only. The
M7 lineage proved the ranking must come from **host-API vs device-kernel
attribution** — the InfiniProfiler-confirmed ranking overturned the
host-residual-inferred one, and L1 exposed a trace-amortization artifact
(the "stream-create churn" was a one-time 42.6 ms vendor init, not per-token
cost). So before iteration 1, and again after any lever that moves ≥1 ms/tok:

**Vertex V-trace (baseline attribution run):**
1. Run the exact fiducial workload under `hcTracer -t api,stream`
   (env `M9CP_TRACE=1` on `tests/m9cp_observe.py` wraps the same run; trace
   to `tracer_out_cp/<ts>/m7trace-style.json`).
2. Isolate the decode window: after the last `hcGraphInstantiate` (M7 method),
   exclude the load/prefill/capture burst.
3. Attribute via InfiniProfiler in `EXCLUSIVE_UNION_WITH_EXPLICIT_CORRELATION`
   mode (M7 precedent, `artifacts/m7_iprofile.json`): per-API + per-kernel
   walls split into HOST (hcLaunchKernel submit, hcStreamSynchronize,
   hcGetDevice storm) vs DEVICE (GEMV/GEMM, RmsNorm/Copy, elementwise).
4. **M7 caveats, carried**: reclassify `hcLaunchKernel` "durations" as HOST
   submit; watch for one-time init bursts (stream-pool init ~42.6 ms once per
   process — never amortize into per-token walls); graph-replay dispatch
   (`hcGraphLaunch`) is expected cheap.
5. Merge into `profile/autohelix_request.json`: each phase wall annotated
   host/device/sync, and the ranked top-path list must cite the attribution
   (e.g. "attn_eager 12 ms/tok: 9.1 device GEMV + 2.1 host launch + 0.8 sync-wait").
   A lever proposal whose evidence lacks attribution is `insufficient_evidence`
   per the loop invariant.

Re-run V-trace after any lever that moves ≥1 ms/tok (rankings shift); the
tracer runs are cheap (one workload pass) relative to the 6–9 min observe.

## 2. Baseline (pin before iteration 1)


```
autohelix_baseline_set:
  path: $SUITE_DIR/baseline.json            # session-local; create it
  values: { cp_decode_ms_tok: <measured> }  # expect ≈ 41–43 (band 41.4–44.3 known)
  goal: { metric: cp_decode_ms_tok, direction: lower, threshold: 34.0 }
  source: { kind: "observe", command: "<ssh-wrapped observe command>", timeout_ms: 1200000 }
  tolerance_pct: 5
  pin: true, pin_label: "cp-paged-8b-p1", campaign_id: "cp-profile-8b"
```

Threshold rationale: 34.0 ≈ −18% vs 41.84, lands CP between TP4-native arms
(33.75/38.46) and its own eager floor; surpass_stop fires mechanically if a
lever lands under it. Ship decision stays human (notes update + optional tag).

## 3. Campaign yaml (draft — final field-check via `autohelix-protocol-reference`)

```yaml
goal: >
  Reduce CP (shim captured paged decoder, Qwen3-8B, P=1) decode ms/tok from the
  41.84 baseline toward <=34.0 without breaking any bitwise parity gate.
  Ship policy: human decides after facts review.
spec_version: source-edit-spec-2
traceability:
  worktree_manifest: snapshots/shim-v3-m9.manifest.md5   # rollback base
  require_rejected_commit: true
memory:
  failed_levers_path: workdir/cp_campaign/failed_levers.jsonl
  require_lever_marker: true
  known_failed_levers:
    - lever: capture-padded-attention
      rejected_ref: "M9-P3 probe9"
      failure_class: vendor_kernel_nonsensitivity
      reason: "F-M9-5: padded-N GEMM not bitwise; attention must stay exact-shape"
    - lever: in-graph-kv-append
      rejected_ref: "L4b probe bisect"
      failure_class: vendor_corruption
      reason: "F-L4b: in-graph dynamic-position writes silently corrupt"
    - lever: reorder-proj-across-layers
      rejected_ref: "L3-ROOTCAUSE-20261208"
      failure_class: execution_order
      reason: "L3 contract: proj_li must follow mlp_{li-1}; all-layers-upfront hoists corrupt"
constraints:
  - "ssh tj-112 'cd $V && set -a && source ../env_v3.sh && set +a && M9_IC_GEMM=1 timeout 560 $PY tests/m9_captured_paged.py gm82 --model /private/zenghua/Qwen3-8B' ; grep -q 'verdict: True' artifacts/m8_vllm_paged_gm82.json"   # stream parity (fast form: use the 0.6B quick gate if wall matters)
  - "ssh tj-112 'cd $V && grep -q M9_IC_GEMM vendored_vllm/vllm_compat_v3.py && test -f vendored_vllm/m9_captured_paged.py'"  # tree sanity
metrics:
  - command: "ssh tj-112 'cd $V && set -a && source ../env_v3.sh && set +a && M9_IC_GEMM=1 timeout 1200 $PY tests/m9cp_observe.py'"
    values: { cp_decode_ms_tok: lower }
acceptance:
  metric_gates:
    - { metric: cp_decode_ms_tok, max_regression_pct: 2 }
scope:
  editable:
    - vendored_vllm/m9_captured_paged.py
    - vendored_vllm/vllm_compat_v3.py
    - tests/m9cp_observe.py
    - tests/m9_captured_paged.py
agent: { timeout_seconds: 1500 }
budget: { iterations: 8 }
```

(The fresh session must verify constraint command syntax against its own shell —
`$V` expansion inside ssh needs the documented backtick escaping; prefer writing
constraint commands as `ssh tj-112 'bash /tmp/<script>'` wrappers to avoid quoting.

## 4. Lever menu (ranked by the P3 cost map; the loop picks ONE per iteration
from `profile/autohelix_request.json` evidence, not from this list blindly)

1. **L-roll — rolling contiguous KV scratch** (expected biggest): today
   `_eager_attn` does `index_select(pk, 0, table)` per layer per step — a full
   block-gather copy of the whole sequence every step. Keep an append-once
   contiguous scratch updated by ONE row-write per step, and only re-gather on
   block-table discontinuity (CoW/admission). Removes ~L × gather copies/step.
   Guard: bitwise gm81/82; scratch must respect F-M8-P1-3 clone discipline.
   V-trace pre-check: if the gather's cost is device-copy-bound rather than
   launch-bound, prefer reducing copy bytes (arena direct-view when the table
   is identity-contiguous) over fewer launches.
2. **L-sync — trim per-step barrier share**: the stitch carries torch+ic syncs
   (F-M8-P1-8). `diag_sync_ms` will size it; candidate: single end-of-step ic
   sync + targeted pre-read syncs only where a torch read follows an ic write.
   Guard: gm82 bitwise + gm83 (near-tie policy).
3. **L-stitch — collapse torch↔ic handoffs**: count `.to_torch()` conversions
   per step (DLPACK→clone barriers); pre-allocate and reuse pinned staging per
   segment boundary (L4a pattern). Removes host overhead, no math change.
4. **L-appbatch — append write shape**: `pk[b,o] = view(...)` per layer per
   step is 36 tiny copies; write via one staged buffer + a single strided copy
   per layer, or fold into the o segment (L3-contract-permitting).
5. **L-icattn — attention via ic buffers into capture** (stretch, gated):
   F-M9-20 proved ic graph recording rejects torch-owned buffers but accepts
   ic-owned ones; if attention staging becomes ic-allocated, capture safety
   returns — BUT F-M9-5 still forbids padded-N, so only exact-shape-per-step
   forms qualify (likely infeasible for growing t; attempt only if 1–4 stall).
6. **Out of scope**: vendor GEMV floor (Ask 1 ticket), native BP/VL legs, TP work.

## 5. Loop discipline (per autohelix contract)

- One lever (`top_path`) per iteration from the ranked evidence file; never two.
- Constraints exit 0 BEFORE gates; failure → revert + `constraint_failed` ledger.
- Gate: `cp_decode_ms_tok` max_regression 2% vs pre-lever observe; pass keeps
  diff, fail reverts + `metrics_reject` (append failed_levers.jsonl).
- Ledger per iteration: `$SUITE_DIR/soft_harness/iter-N.md`; status in
  `$SUITE_DIR/STATUS.md`.
- `surpass_stop` fires at cp_decode_ms_tok ≤ 34.0 — stop the loop, humans ship.
- Any verdict from a `bugfix`/`parse_fix` observation is forbidden — fix and
  re-observe.

## 6. Closeout

1. `autohelix-facts-review` over the campaign facts dir (promo-facts envelope)
   → review page for the human ship decision.
2. Write `notes/CP-PROFILE-RESULT.md`: baseline → per-lever table → final
   ms/tok + near-tie log → gate statuses → findings (F-M9-21+ numbering —
   check the ledger for the next free number first; F-M9-16..20 are taken).
3. Freeze discipline: any kept tree change requires a new manifest
   (`snapshots/`), M7 flow; rollback base for the campaign = tag
   `v2026.12.09-shim-v3-m9` + the post-M9 working files (list them in the
   result doc).
