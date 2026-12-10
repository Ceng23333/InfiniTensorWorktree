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

## Lock (2026-12-10)
- Promoted tree published as ITW tag **v2026.12.10-shim-v3-m9-cpresume**:
  `InfiniTensorWorktree-qwen3-235b/tags/v2026.12.10-shim-v3-m9-cpresume/`
  (shim-v3 copy + cp-resume facts + LOCK + manifest.md5 + tar.gz).
- Frozen candidate verified: vendored_vllm/m9_captured_paged.py
  md5 c51915c9615e36cb4c2879ce3da1ed74.
- Tarball sha256 68ca20b01514575e90032d84c891c995fa9ed93f9bc75366c1284af9fda43f25
  (manifest regenerated FROM tarball bytes after extraction 鈥?verified OK;
  note: direct md5sum -c over the on-disk copy is unreliable on this Lustre
  client, verify via the tarball).
- Rollback ancestor: v2026.12.09-shim-v3-m9 (b62e7718).

## Reproduction + publication (2026-12-10)
- REPRODUCED in the cleaned worktree: observe via autohelix_observe against
  the pinned baseline (integrity 23414ee7...) -> cp_decode_ms_tok = 21.4807
  (vs accepted 22.1461, -3.0% = noise-band; Gate A <= 28.2404 met again,
  downstream surpass_stop). Note: tj-yklw alias was dead; observe ran
  directly on tj-112 (same pod, /etc/hosts yklw-pod-0). Alias re-added as
  127.0.0.1 tj-yklw (self-ssh lacks keys, use direct execution instead).
- PUBLISHED: leaf work committed (1032567..edf074e, 6 logical commits),
  annotated tag v2026.12.10-shim-v3-m9-cpresume (tag object 67cf9d8) on
  HEAD edf074e; pushed to github.com/Ceng23333/InfiniTensorWorktree
  (branch adapt/qwen3-235b-mars + tag verified identical on remote).
- git tooling: portable git 2.43.0 at /private/zenghua/tools/git-portable,
  see $Q/docs/GIT-TOOLING-tj112.md. Junk archived at $W/leaf-archive-20261210.

## Full perf matrix (2026-12-10, in flight)
- Phase 1 (27 cells) running since ~10:17 (pid 588878); phase 2 (12 input-expansion cells)
  waiting, relaunched 10:28:58 (pid 593556) and stable. Rows backfilled mid-run with
  workload-aware backfill (backfill2.sh, /tmp).
- Mid-run reads (decode p50 ms/tok, fid128): CP P1 **22.1229** (== campaign result reproduced
  in matrix form); BP 28.71 / 28.67 / 29.45 (P1/4/8); VL 29.21 / 28.75 / 29.74 (P1/4/8);
  **CPB P4 101.40** — per-token 3.5x worse than BP at P=4 (interleave tax, aggregate
  ~39.5 tok/s vs CP P1 45.2 tok/s). Prefill asymmetry: CP 5.47 ms/tok vs BP 0.66 / VL 0.74.
- Arch diagram redrafted for the iter-4b tree: cp-resume/ARCH-shim-v3-iter4b-20261210.md.

## TP4 campaign (2026-12-10, user-directed preemption of the TP1 matrix)
- TP1 matrix preempted at 20/27 rows (all salvaged/backfilled, clean);
  remaining cells (thr50 tail, phase-2 input-expansion) dropped per user.
- TP4 verdict: LOSES on all three legs at 8B. BP-TP4 33.79 / VL-TP4 36.54
  (fid128, server-accounted) vs their TP1 28.71 / 29.20; CP-TP4 harness
  PASS at 160.6 ms/tok captured (eager 246.7, parity bitwise vs TP4-eager)
  vs TP1 22.12. Full note: shim-v3/TP4-RESULT-20261210.md; rows appended to
  artifacts/m9/matrix_full_20261210/matrix_full.jsonl (23 rows total).
- Operating point of record: TP1 + promoted CP tree (22.12 ms/tok fid128).
