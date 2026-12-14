# PLAN — BATCHED serving at the shimming leg (concurrency > 1)
# 2026-12-14 +08 · host tj-112 · tree shim-v3 · parent: Recipe A of
# notes/QUICKSTART-shimming-generic-20261214.md (B=1 GENERIC serving,
# ladder-verified flat 17.3–17.5 ms/tok across the 12-cell matrix) ·
# status: PLANNED (no code; gate of record = this doc signed off)

## 1. Why (the gap, precisely)

The GG-M3 ladder proves the GENERIC captured serving is flat across the
io-length matrix at **B=1** — but throughput (tok/s) scales only with
per-token latency, and per-token latency is already ≈ the GPU floor
(17.4 ms/tok vs native 18.70). The remaining lever is **concurrency**:
serve N sequences per decode step so one replay amortizes over N tokens.
Today that is structurally impossible at three layers, and this plan names
each:

| layer | B=1 today | what batching needs |
|---|---|---|
| server | `--max-batch-size 1` | batch the scheduler's request set; admission/eviction policy |
| generic graphs | single-request statics: `ids[1] pos[1] total[1] slots[1] embed[1,H]` | statics become `[B, …]` tensors; per-sequence rows refreshed per step |
| attention math | one padded window `q[1,H,1,D] @ K[W,KVH,D]` | batched scores `[B,H,1,W]` with a PER-SEQUENCE device mask (`total_kv` per row) and per-sequence gather rows |

Everything else carries over verbatim: the 36 one-graph-per-layer structure,
AR-in-graph on `_AR_GPG`, the W=4096 position-generic window (already
position-generic; batching adds the BATCH dim, not a position dim), the
AR-in-graph PG discipline, the contiguous virtual block table per sequence.

## 2. Design (the four replacements, mirroring the GG plan's table style)

| # | B=1 bake | batched replacement |
|---|---|---|
| 1 | statics `[1,…]` refreshed per step | `[B,…]` statics; refresh = one batched copy_/fill_ per step (same op count at any B) |
| 2 | one contiguous virtual table (`g_table = arange(W/BS)`) | per-sequence contiguous tables stacked `[B, W/BS]` int32 — still the engine-shaped contiguous truth, one gather `pk[b_table] → [B, W, KVH, D]` |
| 3 | device mask `lanes < total_kv` | row-wise mask `lanes[None,:] < total_kv[:,None]` — same `torch.where`, capturable, no host branch |
| 4 | decode replay per token | replay per BATCH: N tokens per 36 replays — the throughput lever |

Padding correctness (the GG-M1 lesson applied one dimension over): padded
lanes contribute exactly 0 via the additive −inf mask BEFORE softmax —
proven per-sequence at B=1; the batched case must re-prove it PER ROW
(bitwise/near-tie vs N separate B=1 runs on identical inputs — the gate).

Scheduler-side: `--max-batch-size B` admission; sequences of different
lengths coexist (the mask handles ragged total_kv); finished sequences are
masked out of argmax (per-row done flag) — no re-capture on membership
change (the whole point of generic graphs).

## 3. Milestones

| id | gate | artifacts |
|---|---|---|
| **BS-M0** | this plan signed off vs the design laws (torch-only segments; ARs in-graph on `_AR_GPG`; retained statics; device-index everything; per-row mask BEFORE softmax) | this doc |
| **BS-M1** | proto: batched generic graphs (B=2, then B=4) pass the **per-row parity gate** — each row bitwise/near-tie vs its own B=1 run on identical inputs, positions swept (the GG-M1 gate with rows); rope-table + mask + table gather proven batched | `tests/gg_batch_proto.py` (FF_GENERIC=1 + BS_B=2 mode) |
| **BS-M2** | serving: `--max-batch-size B` accepted by the seam; batched statics refresh per step; scheduler admission + per-row done masking; `diag_batch=B` in the observe diag lines | `shim_engine.py` (env `INFINITORCH_M15_TP_BATCH`) |
| **BS-M3** | throughput ladder tool-routed: batch B ∈ {1,2,4,8} × the canonical io cells (128-in × 128/512/1024-out; one long cell 2048×512), 3 observes per point; **metrics: tok/s (primary) AND decode ms/tok per row (must stay within the 17.4-band ±8% — batching must not regress latency)** | ledger iter-N rows + `results/runs/` summaries |
| **BS-M4** | records: milestones/findings/status + ledger distillation + facts + review; lock + publish per the tiered-freeze convention | docs + tag |

## 4. Gates (the hard parts, named now)

- **G-BS-A (per-row parity)**: for B ∈ {2,4}: run N sequences concurrently;
  each row's tokens/logits must match its own B=1 replay on the same inputs
  (near-tie class per parent §8; deterministic divergence = STOP). The p=191
  flip precedent says: compounding-noise flips are recorded per row, judged by
  the same <2/3-per-rank rule.
- **G-BS-B (mask exactness)**: padded lanes (beyond per-row total_kv, and
  rows beyond the live batch) contribute EXACTLY zero — verify per row
  bitwise (the −inf-before-softmax invariant, one dimension over).
- **G-BS-C (no regression)**: decode ms/tok per row within the 17.4-band
  ±8% at every B — batching buys throughput, never costs latency; else
  metrics_reject + revert to B=1 (the B=1 path stays the default until
  BS-M3 passes).
- **G-BS-D (scheduler)**: admission under memory (B × W window rows),
  per-row EOS/done masking coherent across ranks (votes per row), no
  re-capture on batch membership change (0 captures in traffic — the m11
  rule, still standing).

## 5. Risks / notes

- **Window memory scales ×B**: the padded window read is B × W × KVH × D ×
  2B per layer — at B=8, W=4096: ≈8 × the §3 cost of the GG plan
  (0.15–0.4 ms/step at B=1) → ~1.2–3 ms/step at B=8 — acceptable, but the
  BS-M3 ladder measures it (the bucketed-window lever from the parent plan
  applies per-B if needed).
- **Per-sequence KV append in-graph**: the scatter becomes
  `pk[b_t, o_t] = k` with `b_t` per row — device-index tensor scatter, the
  FF-M2c-proven primitive, one dimension over.
- **The scheduler is the vendor's** (`infinilm` AsyncLLMEngine): the seam
  duck-types it; `--max-batch-size` flows through config — the M15 seam
  already carries B=1; BS-M2 must verify the scheduler actually ADMITS B
  requests into one step (it may serialize at the llama-llm layer — that
  would be a vendor-layer ask, recorded, not shimmed).
- **B=1 default stands** until BS-M3 passes; the GG ladder numbers are the
  rollback floor.
- CPU-only assets (checker pattern from `gg_serve_surface_check.py`) extend
  to the batched statics audit before any card time.

## 6. Deliverables

`tests/gg_batch_proto.py` · `shim_engine.py` batched statics + per-row mask
(env `INFINITORCH_M15_TP_BATCH`) · observe driver `diag_batch` line ·
BS-M3 throughput ledger rows · result note
`profile/BATCHED-SERVING-RESULT-<date>.md` · records + lock per the tiered
freeze convention.

## 7. References

Recipe A of `notes/QUICKSTART-shimming-generic-20261214.md` (the B=1 base
this builds on) · `profile/PLAN-generic-decode-graph-20261214.md` (the
position-generic design — batching adds the batch dim) ·
`artifacts/gg/ladder_20261214/rows.jsonl` (the flat B=1 matrix — the
latency floor to preserve) · `vendored_vllm/vllm_qwen3_model_v3.py`
(the ruleset attention whose score math gains the batch dim) ·
M15 finding F-M9-19a (padding corruption class — the correctness cliff this
plan's gates exist for).
