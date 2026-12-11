# Iteration 4b — L-wholelayer torch-only (ACCEPTED, GATE A SURPASSED)

- **Candidate tree**: 8ba7812a → iter-4b edit, md5 pre 8ba7812a9940b217ed57f338dd4600ac → post **c51915c9615e36cb4c2879ce3da1ed74** (tree KEPT).
- **Lever**: torch-only whole-layer graph capture per the probe greenlight (probe verdict: mixed torch+ic closures corrupt BOTH ways; torch-only closures replay bitwise — probe2a). Structure: per layer **2 torch CUDA graphs** — `pre_{li}` = ln1 → proj → pre_attn, `post_{li}` = o → ln2 → mlpa → act → mlpb — with the 4 ic GEMMs (proj/o/mlpa/mlpb) replaced by `torch.matmul` on the SAME (in,out) wT weight copies (pre-transposed outside any graph, no ic handles retained); KV-append + paged attention stay EAGER between the graphs (L4b); L3 execution order preserved; lnf/lmh unchanged; exact shapes only. 74 segments total (2×36 + lnf + lmh).

## Evidence chain
1. **In-process check FIRST (no gate spend)** — `/tmp/ah_iter4b_check.py`:
   - layer-0 eager-vs-replay maxabsdiff **0.0 on every buffer** (q_rope/k_rope/v2/attn_out/ln2/act/h) at **t=1 AND t=5**;
   - 32-token greedy stream **== gm82 artifact `captured.tokens` exactly**.
   - GEMM backend parity pre-check: `torch.matmul` vs `C.matmul_` (infiniops) **bitwise identical on all 7 decoder GEMM shapes** (random bf16 operands).
2. **CONSTRAINT gm82: PASS** — captured stream bitwise vs native HF AND matches eager-ic baseline (`m9cap_gm82_8b.json` verdict true).
3. **Gate observe (autohelix_observe, pinned baseline)**: cp_decode_ms_tok = **22.1461** vs pre-lever 37.1675 (**−40.4%**). Gate A (≤ 28.2404, BP-prod parity) **SURPASSED**; Gate B (13.2895) not reached.
4. **Mechanism trace (M9CP_TRACE=1, diagnostic-only)**: trace `tracer_out_cp/20261210010344` — 16377 hcGraphLaunch + 2037 hcStreamSynchronize over 384 decode steps = **~42.6 hcGraphLaunch/step** (was ~290) and **~5.3 hcStreamSynchronize/step** (was ~150–200). (Traced run's own decode wall 27.7–29.2 ms/tok — tracing overhead; untraced gate observe is authoritative.)

## Bug found and fixed during bring-up (kept as finding)
- First build forked the stream at step 1 (margin 1.375 — structural, not noise). Root cause: **Python late-binding** — `seg_pre`/`seg_post` referenced `seg_ln1`/`seg_o`/… as free variables of `__init__`, so after the layer loop every merged closure resolved to the LAST iteration's (layer-35) stage functions. Fix: bind stage closures as **default args** (`def seg_post(li=li, f_o=seg_o, f_ln2=seg_ln2, …)`). Diagnostic path that found it: all-shape GEMM parity probe (bitwise) → eager full-step bisect vs native (diverged) → merged-closure vs manual-replication confrontation (closure garbage 11136, manual bitwise 6.78) → free-variable inspection.

## Disposition
- **surpass_stop** recorded (ledger iter 5, metrics_after only, lever_kind none). **Tree KEPT** at c51915c9615e36cb4c2879ce3da1ed74. Humans decide ship per protocol.
- Local artifacts: `iter-4b-pre.py` (revert point, md5 8ba7812a), `iter-4b.py` (accepted edit), `ah_iter4b_check.py` (+ gemm/stream/bisect/stagecmp/cvsm probe scripts).
