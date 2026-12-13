# cp-profile-8b-resume — Campaign Result (CLOSEOUT, Gate A surpassed)

Date: 2026-12-10. Status: campaign at stop; ship decision is HUMAN-OWNED (this doc + the promo-facts review page are the decision inputs).

## Headline

**Gate A SURPASSED at iter-4b: cp_decode_ms_tok 37.1675 → 22.1461 (−40.4%)** — BP-prod parity (≤ 28.2404) achieved. Gate B (VL-prod parity, ≤ 13.2895) **not reached**. gm82 bitwise constraint PASS. Candidate tree KEPT at md5 **c51915c9615e36cb4c2879ce3da1ed74**.

## Condition revision history

| date | event |
|---|---|
| 2026-12-09 | Resume: candidate 8ba7812a re-pinned at 37.1675; original goal first ≤ 36.0 (prior campaign context: 41.5519 pinned → 38.6842 accepted via L-roll + L-appbatch, stopped at plateau). |
| 2026-12-09 | Same-tree observe drift 37.1675 → 38.1339 (+2.6%, identical md5) → finding F-M9-29; tiebreaker protocol adopted. |
| 2026-12-09 | iter-3 L-stitch gate-observe +5.75% → in-process A/B showed edit FASTER → rejected/reverted per contract as gate-noise. |
| 2026-12-10 | Operator condition revision: **Gate A = BP-prod parity 28.2404**, **Gate B = VL-prod parity 13.2895**; former ≤36.0 goal **demoted to internal milestone**. Baseline re-pinned (label `cp-paged-8b-8ba7812a-gateA`), snapshot unchanged (human-justified pinned-definition override). |
| 2026-12-10 | iter-4b L-wholelayer-torchonly → **surpass_stop**, Gate A passed at 22.1461. STOP. |

## Per-iteration table

| iter | lever | verdict | before | after | note |
|---|---|---|---|---|---|
| 3 | L-stitch | metrics_reject | 37.1675 | 39.25 (gate-observe approx.; A/B: edit 37.088 vs reverted 37.423) | gate fail +5.75% classified noise per F-M9-29 (in-process A/B: edit −0.34 ms/step faster); reverted; retry queued as iter-5 |
| 4b | L-wholelayer-torchonly | **surpass_stop (Gate A)** | 37.1675 | **22.1461** | 2 torch CUDA graphs/layer; gm82 PASS; tree KEPT |

## Lever mechanism (iter-4b: L-wholelayer-torchonly)

Torch-only whole-layer graph capture, per probe greenlight (mixed torch+ic closures corrupt BOTH ways; torch-only closures replay bitwise). Per decoder layer, **2 torch CUDA graphs**:

- `pre_{li}` = ln1 → proj → pre_attn
- `post_{li}` = o → ln2 → mlpa → act → mlpb

The 4 ic GEMMs (proj/o/mlpa/mlpb) are replaced by `torch.matmul` on the SAME (in,out) wT weight copies (pre-transposed outside any graph, no ic handles retained). KV-append + paged attention stay **EAGER between the graphs**; L3 execution order preserved; lnf/lmh unchanged; exact shapes only. **74 segments total** (2×36 + lnf + lmh).

## Correctness + mechanism evidence

- **GEMM backend parity pre-check**: `torch.matmul` vs `C.matmul_` (infiniops) **bitwise identical on all 7 decoder GEMM shapes** (random bf16 operands).
- **In-process check (no gate spend)**: layer-0 eager-vs-replay maxabsdiff **0.0 on every buffer** (q_rope/k_rope/v2/attn_out/ln2/act/h) at t=1 AND t=5; 32-token greedy stream == gm82 artifact `captured.tokens` exactly.
- **gm82 8B stream parity: PASS** — captured stream bitwise vs native HF AND matches eager-ic baseline (`m9cap_gm82_8b.json` verdict true).
- **Mechanism trace (M9CP_TRACE=1, tracer `tracer_out_cp/20261210010344`)**: 16377 hcGraphLaunch + 2037 hcStreamSynchronize over 384 decode steps = **~42.6 hcGraphLaunch/step** (was ~290) and **~5.3 hcStreamSynchronize/step** (was ~150–200). Traced run's own decode wall 27.7–29.2 ms/tok — tracing overhead; **ranking-only**, the untraced gate observe (22.1461) is authoritative.

## Findings

- **F-M9-29** — same-tree observe drift 37.1675→38.1339 (+2.6%, identical md5 8ba7812a, minutes apart) exceeds the 2% metric gate: gate tighter than noise. Tiebreaker protocol: on gate fail, run ONE reverted-tree observe; if it also reads > baseline×1.02 → drift confirmed, reject kept, then `autohelix_baseline_reproduce` re-absorbs drift; only a within-band reverted read stands as true regression.
- **F-M9-30** — merged closures must bind stage fns via **default args**: free-variable references resolve to the LAST loop iteration's functions (silent layer-35-for-layer-0 corruption). Found during iter-4b bring-up: first build forked the stream at step 1 (margin 1.375, structural); diagnosis path: all-shape GEMM parity probe (bitwise) → eager full-step bisect vs native (diverged) → merged-closure vs manual-replication confrontation (closure garbage 11136, manual bitwise 6.78) → free-variable inspection.

## Comparison vs production references

- **BP-prod 28.2404 — Gate A: parity ACHIEVED** (22.1461 ≤ 28.2404, 21.6% under the wall).
- **VL-prod 13.2895 — Gate B: NOT reached.** Distance 8.86 ms/tok ≈ the **GEMV bandwidth floor (~10–11 ms/tok, stack-independent)** + remaining eager attention/KV-append structure; closing it requires different levers, not more of the same.

## Freeze discipline

- **Tree KEPT** at accepted candidate md5 **c51915c9615e36cb4c2879ce3da1ed74**.
- **Revert point**: pod `/tmp/iter-4b-pre.py` (md5 8ba7812a9940b217ed57f338dd4600ac); local mirror `cp-resume/iter-4b-pre.py`. Accepted edit: pod `/tmp` bring-up + local `cp-resume/iter-4b.py`.
- **Rollback base tag**: `v2026.12.09-shim-v3-m9`.
- Baseline pinned: label `cp-paged-8b-8ba7812a-gateA`, snapshot {"cp_decode_ms_tok": 37.1675}, tolerance 5%, integrity 23414ee747e8e215ff5ba86d6716a5287af219eabef919bbac2c93df4abed1ae.

## Exact re-run commands

Observe (gate metric, pinned baseline):
```
ssh tj-yklw 'bash /private/zenghua/worktrees-xstream-20261207/shim-v3/tests/m9cp_evalscope_observe.sh'
```
gm82 constraint (bitwise stream parity):
```
ssh tj-yklw 'bash /tmp/m9cp_constraint_gm82.sh'
```

## Honest limitations

- **Single host** (tj-yklw); no cross-host variance measured.
- **10-request evalscope sample**; small-n noise is exactly why F-M9-29 exists.
- **Mechanism numbers are tracer-inflated and ranking-only** (traced wall 27.7–29.2 vs untraced 22.1461); use for attribution, not absolute wall claims.
- **CP campaign metric semantics**: evalscope CP-leg accounting — NOT directly comparable to production legs' client-side streaming accounting (that is why gates were defined as production-wall parities rather than raw number equality).

## Ledger provenance

Ledger (cp-resume/ledger.jsonl): 2 lines — iter 3 metrics_reject (before 37.1675 / after 39.25 approx), iter 5 (label 4b) surpass_stop (after 22.1461, metrics_after only, lever_kind none). Baseline pinned, untouched; integrity verified.
