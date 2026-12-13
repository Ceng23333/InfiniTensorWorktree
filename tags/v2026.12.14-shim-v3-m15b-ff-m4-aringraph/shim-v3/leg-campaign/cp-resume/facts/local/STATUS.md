# STATUS — cp-profile-8b-resume (updated 2026-12-10 by ah-book bookkeeping pass)

## Campaign state
- **2026-12-10 iter-4b: GATE A SURPASSED — campaign at stop.** Candidate tree KEPT at **c51915c9615e36cb4c2879ce3da1ed74** (torch-only whole-layer graphs). cp_decode_ms_tok 37.1675 → **22.1461** (−40.4%). gm82 PASS. Ledger 2 lines (iter 3 metrics_reject, iter 4b surpass_stop). Humans decide ship (Gate B 13.2895 not reached).
- Baseline: `cp-resume/baseline.json` pinned, label `cp-paged-8b-8ba7812a-gateA`, snapshot {"cp_decode_ms_tok": 37.1675} (UNCHANGED — snapshot not re-observed), tolerance 5%, integrity 23414ee747e8e215ff5ba86d6716a5287af219eabef919bbac2c93df4abed1ae.

## Contract
- **Observe command**: `ssh -o BatchMode=yes tj-yklw 'bash /private/zenghua/worktrees-xstream-20261207/shim-v3/tests/m9cp_evalscope_observe.sh'` (timeout 1_800_000 ms).
- **Stop gates (operator condition revision, 2026-12-09/10)**:
  - **Gate A** — surpass_stop at cp_decode_ms_tok ≤ **28.2404** = BP-prod parity.
  - **Gate B** — ship-grade at ≤ **13.2895** = VL-prod parity.
  - Former ≤36.0 goal **demoted to internal milestone**.
- **Constraints**: gm81/gm82 bitwise gates (iter-3 gm82 PASS).
- **Tiebreaker protocol (F-M9-29)**: on gate fail, run ONE reverted-tree observe; if it also reads >baseline×1.02 → drift confirmed, reject kept, then `autohelix_baseline_reproduce` re-absorbs drift; only a within-band reverted read stands as true regression.
- **Plateau rule**: 2 consecutive |Δ| < 0.3 ms/tok.

## Decision log
- 2026-12-09: pinned pre-lever baseline at 8ba7812a (37.1675).
- 2026-12-09: same-tree observe drift 37.1675 → 38.1339 (+2.6%, identical md5) → finding **F-M9-29**; gate (2%) tighter than noise; tiebreaker protocol adopted.
- 2026-12-09: iter-3 L-stitch gate-observe +5.75% → in-process A/B proved edit faster (37.088 vs 37.423) → classified noise, rejected + reverted per contract; crashed before ledger write.
- 2026-12-10 (this pass): ledger iter-3 recorded (metrics_reject); **operator condition revision applied** — production walls as two stop gates (Gate A 28.2404 / Gate B 13.2895), ≤36.0 demoted to milestone; baseline re-pinned with new goal, snapshot unchanged (human-justified pinned-definition override).

## Findings
- **F-M9-29**: same-tree observe drift 37.1675→38.1339 (+2.6%, identical md5 8ba7812a, minutes apart) exceeds the 2% metric gate — gate tighter than noise. Tiebreaker protocol adopted (see Contract). Also appended to local FINDINGS.md.

## Iterations
| iter | lever | verdict | before | after | note |
|---|---|---|---|---|---|
| 3 | L-stitch | metrics_reject | 37.1675 | 39.25 (gate-observe approx.; A/B: edit 37.088 vs reverted 37.423) | gate-noise reject; reverted; retry iter-5 |
| 4b | L-wholelayer-torchonly | **surpass_stop (Gate A)** | 37.1675 | **22.1461** | 2 torch graphs/layer, ic GEMMs→bitwise torch matmuls; gm82 PASS; hcGraphLaunch ~290→~42.6/step, hcStreamSync ~150-200→~5.3/step; tree KEPT c51915c9 |

## NEXT STEPS
- **STOP — Gate A surpassed at iter-4b (22.1461 ≤ 28.2404).** Ship decision is human-owned.
- If the operator re-opens the campaign: iter-5 = L-stitch retry (tiebreaker protocol F-M9-29), iter-6 = L-ewshape, iter-7 = L-d2dlite, budget to iter 8. Gate B = 13.2895.
- F-M9-30 (from iter-4b bring-up): merged closures must bind stage fns via default args — free-variable references resolve to the LAST loop iteration's functions (silent layer-35-for-layer-0 corruption).
