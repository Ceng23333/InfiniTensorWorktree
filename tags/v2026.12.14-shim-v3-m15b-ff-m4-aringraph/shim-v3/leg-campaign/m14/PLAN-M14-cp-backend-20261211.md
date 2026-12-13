# PLAN — M14: `captured_tp` engine for the infinitorch shim (the CP captured path as underlying),
# with the InfiniLM native entry leg kept ON DEMAND

Written: 2026-12-11 · Status: **PLANNED** (no gate run yet) · Host: tj-112
Parent: M13 (standard-form naming + NI decline) · Frozen bases: `CapturedTP4`
(`vendored_vllm/m9_tp4_captured.py`, md5 `96191792`, iter-4 tree — UNMODIFIED,
per the m10–m12 frozen-module rule) and the M11.1 CP served column
(25.15–31.45 ms/tok, the acceptance anchor).

## Objective

Make the **CP captured-TP4 path usable as an underlying engine of the
infinitorch shim** through an EXPLICIT engine object with a lifecycle —
NOT a `generate(backend=...)` kwarg (rejected in operator review: the CP path
changes the deployment shape — TP4-sharded weights across 4 rank threads,
arena sizing, capture-once warm-up that can run ~27 min — so it is a
construction/resource concern, not a per-call concern; hiding it inside
`generate()` would silently shard + capture per call and conflate construction
with execution). `model.generate()` itself stays untouched. The engine object
is explicit, resource-scoped, and declined at ATTACH time:

```python
from infinitorch.backends import captured_tp
engine = captured_tp.attach(hf_dir="/private/zenghua/Qwen3-8B",
                       cards=(4, 5, 6, 7), max_len=8192)  # shards + binds + arena
engine.warm(positions=3136)                                # capture ahead of traffic
out = engine.generate(input_ids, max_new_tokens=128)       # served step loop
engine.stats()                                             # decode p50, votes, parity
engine.release()                                           # free the 4 cards
```

Unsupported combinations decline AT ATTACH with the structured
`ShimNotImplemented` (MoE × captured_tp, <4 cards, non-dense, arena-overflow).

Precedent: `tests/m11_cp_tp4_server.py` already demonstrates the pattern at the
HTTP level (OpenAI shell → `CapturedTP4`, 5/5 ladder cells, all gates green).
M14 lifts that into a shim engine object + loader + declines, with the same
lifecycle discipline the CP campaign used (build → warm → begin → eval → stats).

## Non-goals

- NO edits to the frozen `CapturedTP4` module or its `TP4Rank` (adapter-only).
- NO `backend=` kwarg on `model.generate()` (rejected — see Objective); the
  native `generate()` path is untouched.
- No MoE on this engine (structured decline), no B>1 scheduling, no streaming
  changes, no ic-GEMM introduction into the TP4 path (the frozen module is
  torch-only by design).
- No perf tuning: the gate REPRODUCES the M11.1 served column; tuning is a
  later, separate decision (human).

## Work items

| # | item | notes |
|---|---|---|
| W1 | **Engine API + resource matrix in standard form**: `captured_tp.attach(...)` lifecycle (module `infinitorch/backends/captured_tp.py`; `backends/__init__.py` keeps `cp_tp4 = captured_tp` as a legacy import alias, recorded in the M13 mapping table) (attach → warm → generate/step → stats → release); `ni.require_engine("cp_tp4", model_kind, cards)` — declines at ATTACH: ``moe × captured_tp`` ("MoE not implemented on the captured engine"), ``<4 free cards`` ("captured_tp requires 4 accelerator devices"), non-dense template, `max_prompt+margin > max_len` (config error) | extends `ni.py` M13 pattern; every decline is `ShimNotImplemented` with hint; `generate()` untouched |
| W2 | **TP4 sharding loader**: HF checkpoint → per-rank shards for `TP4Rank` (attention head-range splits, MLP column/row splits, per-rank placement on the 4 device threads, one process) — runs inside `attach()` | reuse the shim loader discipline: state_dict key parity + a reconstruction check (all-reduce/concat of shards == whole tensor, checksummed) — the M12 fused-vs-per-expert lesson applied |
| W3 | **Plan-binding audit**: AST-parse the HF `modeling_qwen3.py` → class/op inventory → audit vs `TP4Rank` structure (module kinds + names) → fail LOUDLY on drift | keeps the v3 "file is the entry" contract honest even though the CP engine's math is frozen in `TP4Rank` |
| W4 | **Engine adapter** `infinitorch/backends/captured_tp.py`: build (arena `max_len`), warm-ahead port (span-by-span `/admin/warm` logic, lazy-build counter must be 0 in measured traffic), step/generate loop, parity probes (captured-vs-eager short + at-context), cross-rank votes, accounting (rank-0 decode-loop wall / nsteps; cell p50), `release()` | ports `m11_cp_tp4_server.py`'s cycle; zero edits to the frozen module; env knobs only (`CP_TP4_MAXLEN` pattern) |
| W5 | **Gate driver** `tests/run_m14_gate_20261212.sh` (stages below) → `artifacts/m14/…` | marker `M14_CP_BACKEND_GATE_DONE` |
| W6 | **Result note + quick-start Example 4** (`notes/QUICKSTART-infinitorch.md` gains the captured_tp engine example) | numbers only from the gate |

## Gate stages (all measured phases host-exclusive; preflight = pkill stale servers + `ht-smi` tenant check, fail closed)

**Execution structure — 1 adapting job + 2 leg reruns.**

**Leg tags (explicit):** `shimming` = served through the infinitorch shim stack
(the `captured_tp` engine / shim server surfaces); `native` = the InfiniLM
production entry `inference_server.py`. Every leg below carries its tag in the
name.

| unit | what | leg rerun? |
|---|---|---|
| **J1 adapting job** | the `captured_tp` engine adaptation (W1 declines + W2 TP4 sharding loader + W3 bind audit + W4 adapter) | — |
| **R1 CP-shimming leg rerun** | the captured path re-served THROUGH the infinitorch engine (`captured_tp`) — the CP leg under the shimming tag | ✔ the CP-shimming leg |
| **R2 InfiniLM-native leg rerun** | the production entry (`inference_server.py`, graph-on + tune4 envs, fid128 probe) re-run as a campaign stage — native tag | ✔ the InfiniLM-native leg |

| stage | what | PASS criterion |
|---|---|---|
| **G-A declines** (J1) | (MoE, captured_tp attach) / (dense, 1 card) / (dense, cpu) — structured declines AT ATTACH | all `ShimNotImplemented`, correct surface/op, never vendor crashes; `generate()` never invoked on a failed attach |
| **G-B sharded loader** (J1) | `attach()` loads Qwen3-8B → 4 rank shards; reconstruction checksum vs whole-tensor reference; key parity vs checkpoint | 0 missing / 0 unexpected; checksums equal |
| **G-C bind audit** (J1) | HF file inventory vs `TP4Rank` | bind passes; drift fails loudly |
| **G-D R1 CP-shimming leg rerun** (J1 acceptance) | `engine.generate()` over the 5-cell ladder (fid128 + in2k/in4k × 128/512), `engine.warm()` per cell, cards 4–7, `max_len=8192` | 5/5 cells sane (rc 0, exact tokens, votes ✔, parity ✔ at each context, 0 lazy builds) and decode p50 within ±8% of the M11.1 column (25.15 / 26.86 / 28.25 / 30.52 / 31.45) |
| **G-E NI ledger** (J1) | every attach decline + any NI hit lands in the ledger | rows present, deduped summary updated |
| **G-F R2 InfiniLM-native leg rerun** | production entry `inference_server.py --tp 4 --enable-graph` + tune4 envs (`INFINI_MAX_NUM_BATCHED_TOKENS=4096`, `INFINI_LONG_PREFILL_THRESHOLD=2048`) on cards 0–3, fid128 probe via `tests/leg_stream_probe.py --leg BPprod_r2` (client-side accounting) | probe p50 ≤ 28.99 × 1.10 (M11 A/B graph-on anchor; tune4 anchor 27.03) with 10/10 requests, 0 errors, 1280 tok — accounting caveat: client-side streaming, never compared numerically against G-D's server-internal CP numbers |

After the gate, both legs (CP-shimming, InfiniLM-native) remain **on demand** (recipes inline above and in
QUICKSTART): R1 via `captured_tp.attach(...)`, R2 via the G-F invocation —
queued behind markers, never concurrent with a measuring phase.

## InfiniLM native entry leg — ON DEMAND protocol (the "while" clause)

**The InfiniLM native entry is exactly the production entry
`inference_server.py`** — the hybrid-graphfix ISO tree
(`/private/zenghua/worktrees-iso-20261206/dsv4-round27/hybrid-graphfix`),
`infinilm/server/inference_server.py --device mars --tp 4` (native `DistConfig
tp_size` enumeration → cards 0–3), `--enable-graph` the productive flip (M11:
36.93 eager → 28.99 graph-on; tuned `INFINI_MAX_NUM_TOKENS=4096` +
`INFINI_LONG_PREFILL_THRESHOLD=2048` → 27.03). Accounting is CLIENT-side
streaming via `tests/leg_stream_probe.py` (`##autohelix[…]` walls) — a
different accounting family from both the CP engine (server-internal) and the
shim server: never compared across families without the caveat.

(NB: `tests/eval_8b_server_infinilm_paged.py` — QUICKSTART Example 1 — is the
*shim tests server*, a different surface used by the M13 shimming-leg gate.
The on-demand leg below is the production entry, not that server.)

This leg is NOT part of the M14 gate; it is kept runnable **on demand** for
two purposes:

1. **Reference anchor** — same-day production-entry comparison when a
   captured_tp engine number needs context ("is the captured engine better
   than the production entry at this context?"), compared against the M11
   history band (28.99 A/B / 27.03 tune4, client-side accounting).
2. **Regression watch** — after any ISO-tree or env change, one fid128 probe
   proves the production entry still reproduces its band (this leg does not
   import the infinitorch package, so M14 code cannot affect it — cheap
   sanity, not a requirement).

**On-demand invocation** (verbatim M11 shared-arg contract, Arm B / graph-on):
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
pkill -9 -f inference_server.py; pkill -9 -f eval_8b_server; sleep 3   # takeover discipline
env $PY $ISO/infinilm/server/inference_server.py \
  --model /private/zenghua/Qwen3-8B --device mars --tp 4 \
  --enable-paged-attn --block-size 256 --num-blocks 512 \
  --max-new-tokens 128 --ignore-eos --enable-graph \
  --host 127.0.0.1 --port 8821 > /tmp/bp_prod_on_demand.log 2>&1 &
# wait for server ready, then the M11 probe contract:
$PY tests/leg_stream_probe.py --port 8821 --model qwen3-8b --leg BPprod_on_demand
# verdict wall: ##autohelix[BPprod_on_demand_decode_ms_tok=<p50>] in the probe output
pkill -9 -f inference_server.py
```

**Sequencing discipline** (measured phases never share the host):
- The production entry inference_server.py (cards 0–3) and the captured engine (cards 4–7) never
  run concurrently; either order is fine, gated by the preflight + a marker
  file (`logs/m14/M14_BPPROD_ON_DEMAND_DONE` / `M14_CP_PHASE_DONE`) so a later
  stage waits rather than overlaps.
- If a production-entry on-demand run is requested WHILE a CP gate stage is
  measuring, the request queues behind the stage's marker (same pattern as
  M11.1's `CP_WAIT_SWEEP`).

## Expectations (set now, measured in G-D)

- CP profile inherited (server-internal accounting): ≈+25% slower than the BP shim-server graph-on band at ~63-token prompts,
  −5…−16% faster at ≥2.5k prompts; one-time capture warm-up per server start
  (full ladder ≈ 1616 s capture; per-cell warm 116–693 s).
- B=1 sequential decode; per-request decoder rebuild discipline per M8 ledger.
- F-M9-13: capture state is process-wide (class lock) — one CP backend
  instance per process.

## Risks / knowns

- TP4Rank structure is Qwen3-8B-specific — W3's audit is what keeps other
  dense sizes honest; non-8B dense = structured decline until a TP4Rank variant
  exists (recorded, not silently attempted).
- F-M13-1 (infinitorch CapturedStaticDecoder parity break) is UNRELATED to this
  backend (CP's capture ladder is its own); still scheduled as its own fix.
- Arena bound: prompts beyond `max_len`-margin decline with a clear hint.

## Deliverables

- `infinitorch/backends/captured_tp.py` (engine adapter) — TP4 sharding loader
  (+ reconstruction proof) · backend/device declines · bind audit ·
  `tests/run_m14_gate_20261212.sh` · artifacts + result note · QUICKSTART
  Example 4 · lock + publish per house convention (tag
  `v2026.12.12-shim-v3-m14-cpbackend`, name TBD at lock).

## Naming note (M13 standard form)

`captured_tp` is the pymodule/engine name of record (self-describing: graph-captured
tensor-parallel decode). The campaign-era `cp_tp4` survives ONLY as a legacy import
alias (`backends/__init__.py`: `cp_tp4 = captured_tp`) and in historical prose — it is
not used as a pymodule name, per the M13 rule that campaign jargon never becomes
the public API surface. Legacy-alias row appended to the M13 mapping table.

## References

`m11_cp_tp4_server.py` (the proven shell) · `MILESTONE-M11.1-…` (CP column +
D1–D6 design decisions) · `M13-STANDARD-NAMING-RESULT.md` (decline pattern) ·
`notes/QUICKSTART-infinitorch.md` (BP on-demand recipe = Example 1) ·
`vendored_vllm/m9_tp4_captured.py` (frozen, md5 `96191792`).
