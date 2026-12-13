# TP4-MATRIX-RERUN-RESULT.md — 3-leg TP=4 perf matrix rerun (Qwen3-8B)

Date: 2026-12-10 19:54–20:01 +08:00 · Host: tj-112 · Tree: shim-v3 (frozen lever tree,
`vendored_vllm/m9_tp4_captured.py` md5 `425aded77e6087fb03a168381390bd6b`)
Workload: gsm8k200 general_qa, LIMIT=10, max_tokens=128, temperature 0 (greedy), P=1.
Rerun driver: `tests/run_tp4_matrix_rerun_20261210.sh` (cells verbatim from the proven
`run_tp4_phaseA_20261210.sh` + campaign `m9tp4_observe.sh`); fresh dir
`artifacts/m9/matrix_tp4_rerun_20261210/` — morning reference untouched.

## 1. Perf matrix — decode ms/tok p50 (fid128)

| leg | stack | cards | morning 11:21–11:25 | rerun 19:54–20:01 | Δ | sanity |
|---|---|---|---|---|---|---|
| BP-TP4 | InfiniLM native paged, :8810 | 0–3 | 33.7924 | **34.1445** | +1.0% | 10 req / 1280 tok ✔ |
| VL-TP4 | vendored mars vLLM (tp=4, eager, gmu 0.85), :8811 | 0–3 | 36.5372 | **39.2741** | **+7.5%** | 10 req / 1280 tok ✔ |
| CP-TP4 | captured TP4 harness (`m9tp4_observe.sh`) | 4–7 | (pre-fix tree 160.65¹) | **22.3578** | — | bitwise vs eager ✔, votes match ✔, 32 tok/31 steps ×4 ranks ✔ |

¹ morning CP number was the pre-campaign-fix tree (ranks 1–3 eager fallback, F-M9-13/14);
not comparable to the frozen lever tree.

Context references (tp=1, same workload family): BP 29.07 / VL 28.98 (fiducial paged legs) /
CP 41.84 fid. Accountings differ: BP/VL rows are server-internal decode accounting via
evalscope latency JSON; CP-TP4 is the harness p50 per-step decode wall at 32 tokens
(single prompt) — cross-leg comparisons are directional, not absolute.

## 2. Reading

- **BP-TP4 reproduces within ~1%** (34.14 vs 33.79): the morning reference — and the
  campaign's goal threshold "≤ 33.79 = BP-TP4 parity" — stands. BP remains the strongest
  TP4 served reference.
- **VL-TP4 drifted +7.5%** (39.27 vs 36.54; p90 39.73 vs 38.73; mean 38.61 vs 36.96).
  Same tree, same knobs, both runs sanity-clean. Outside the ±5% semantics band — a real
  run-level shift, consistent with the regime behaviour recorded as F-TP4-4 on the CP
  harness. If this number feeds a ship decision, take one more VL sample before citing.
- **CP-TP4 = 22.3578** matches the campaign gate run (22.36) and the day's band
  (22.06–22.74 across 7 independent observes). Eager in-process reference this evening:
  222.16 ms/step on cards 4–7. Known cost F-TP4-6 visible again (step-1 lazy build:
  rank-0 step max 24.5 s; p50 unaffected). Ranking: CP-TP4 (harness) ≪ BP-TP4 < VL-TP4,
  with the harness-vs-served accounting caveat.
- GPUs idle before and after (`ht-smi` no process); server tree-kill hygiene applied
  between cells.

## 3. Files

- `artifacts/m9/matrix_tp4_rerun_20261210/matrix_tp4_rerun.jsonl` — 3 rows
- `…/BP_TP4_fid128.latency.json`, `…/VL_TP4_fid128.latency.json`
- `leg-campaign/cp-tp4/observes/obs_20261210195923.{json,log}` — CP observe artifacts
- `logs/m9/matrix_tp4_rerun/` — per-cell server/evalscope logs; wrapper log
  `logs/m9/matrix_tp4_rerun_launcher.log` (documents a wrapper parse bug on the CP row:
  greedy `sed` left the trailing `]`; row appended by controller post-run — value
  unaffected, source obs json is authoritative)
