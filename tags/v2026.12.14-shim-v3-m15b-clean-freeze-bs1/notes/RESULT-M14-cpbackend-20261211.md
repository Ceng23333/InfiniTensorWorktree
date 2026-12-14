# RESULT — M14: `captured_tp` engine backend (the CP captured path as underlying)

Date: 2026-12-11 · Host: tj-112 · Verdict: **PASS** (all six gate stages)
Tag: `v2026.12.11-shim-v3-m14-cpbackend` (lock/publish per house convention)
Plan: `PLAN-M14-cp-backend-20261211.md` · Gate driver:
`tests/run_m14_gate_20261212.sh` (marker `M14_CP_BACKEND_GATE_DONE rc=0`,
17:38:08) · Artifacts: `artifacts/m14/m14_cp_backend_gate_20261212/`

## What landed

- `infinitorch/backends/captured_tp.py` — the engine object (adapter-only;
  frozen `vendored_vllm/m9_tp4_captured.py` md5 `961917921f…` verified at
  attach and never edited). Lifecycle: `attach(hf_dir, cards, max_len)` →
  `warm(positions)` → `generate(input_ids, max_new_tokens)` → `stats()` →
  `release()`. F-M9-13 honored: one engine per process (second attach
  declines). `model.generate()` untouched; NO `backend=` kwarg.
- `infinitorch/backends/__init__.py` — `cp_tp4 = captured_tp` legacy alias
  (M13 mapping-table row appended here).
- `infinitorch/ni.py` — `require_engine(...)`: attach-time structured
  declines (`ShimNotImplemented`, surface `"engine"`); the (dense, cpu)
  decline reuses the M13 device gate (surface `"device"`).
- `tests/m14_gate_engine.py` — gate engine surface (`declines` / `bind` /
  `ladder`).

## Gate results (gate_result.json: all PASS)

| stage | what | result |
|---|---|---|
| G-A/G-E | attach declines + NI ledger | PASS — (MoE × captured_tp → `engine/moe`), (dense, 1 card → `engine/cards`), (dense, cpu → `device/cpu`); ledger rows deduped; no engine object survives a declined attach |
| G-B | W2 sharded loader | PASS — Qwen3-8B → 4 rank shards: 0 missing / 0 unexpected keys; 253/253 reconstruction checksums equal (concat of rank shards == whole checkpoint tensor, fp32-byte sha256) |
| G-C | W3 bind audit | PASS — AST inventory of the HF modeling file vs the TP4Rank plan: no drift (benign allowances: `rotary_emb`, the ForCausalLM→Model holder) |
| G-D | R1 CP-shimming leg (J1 acceptance) | PASS — engine.generate() over the 5-cell ladder; 5/5 cells sane (10 reqs, exact tokens, votes ✔, parity ✔, **0 lazy builds**), all within ±8% of the M11.1 served column |
| G-F | R2 InfiniLM-native leg | PASS — production entry, cards 0–3, fid128 probe (client-side accounting): p50 **27.11** ≤ 31.89 band, 10/10 requests, 0 errors, 1280 tok |

### G-D ladder vs the M11.1 anchors (server-internal accounting)

| cell | engine p50 (ms/tok) | M11.1 anchor | band max | in band |
|---|---|---|---|---|
| fid128 (×128) | 24.51 | 25.15 | 27.16 | ✔ (better than anchor) |
| in2k_128 | 28.21 | 26.86 | 29.01 | ✔ |
| in2k_512 | 29.58 | 28.25 | 30.51 | ✔ |
| in4k_128 | 31.54 | 30.52 | 32.96 | ✔ |
| in4k_512 | 33.37 | 31.45 | 33.97 | ✔ |

Attention graphs: 201,960/rank live at the 5.6k position, 0 eager fallbacks
anywhere in the run. Frozen md5 recorded in every row.

## Notes / knowns

- The ladder prompts are the raw instruction template (no chat template —
  the engine API takes token ids/strings directly), so per-request prompt
  lengths sit ~16 tokens below the evalscope cells; decode p50 is
  context-dominated and every cell stayed in band (G-F's native leg stays a
  separate accounting family, per plan — never compared numerically to G-D).
- Loader-check lesson (recorded): TP4Rank `W` keys are per-LAYER
  (`layers.<N>.<sfx>`, every rank holds every layer's shard) — the
  reconstruction check keys on the checkpoint layer index, rank identity is
  the instance.
- After the gate both legs remain ON DEMAND: R1 via
  `captured_tp.attach(...)` (QUICKSTART Example 4), R2 via the G-F
  invocation (M11 shared-arg contract); markers
  `logs/m14/M14_CP_PHASE_DONE` / `M14_BPPROD_ON_DEMAND_DONE` sequence the
  host.
