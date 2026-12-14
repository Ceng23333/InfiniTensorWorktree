# LOCK — c610 MiniCPM5-16A3 native vLLM baseline (M1) — 2026-12-14

Plan: PLAN-C610-minicpm5-shim-campaign-20261214.md (M1) · status: **M1 EXIT ✓**
(with the TP2 deviation below). This lock is the reference leg for the M4
campaign (shim vLLM vs native vLLM, same TP).

## 1. Checkpoint reshard (prerequisite) — PASS

- Source: `/home/admin01/models/minicpm5.16a3.v0314/pytorch_model.bin`
  (30,009,918,237 bytes, untouched; original dir never modified).
- Output: `/home/admin01/models/minicpm5.16a3.v0314-st/` — 8 safetensors
  shards (≤4 GiB) + `model.safetensors.index.json` + config/tokenizer/
  custom-code files copied byte-identical.
- **Parity: 13,269/13,269 tensors byte-identical** (bin → st round-trip,
  per-tensor sha256; `M1_RESHARD_PARITY_OK`). Manifest:
  `artifacts/c610/minicpm5/m1/m1_reshard_manifest.json`.
- Why: vllm face + the serve-surface gate contract on the index (single-file
  → gate returns [] by design — proven live on Recipe C).

## 2. Native vLLM baseline — LOCKED at TP2

Server: dl-vllm image `dl-vllm-minicpm5-16a3-qy:v2026.09.21`, vllm 0.21.0,
`--served-model-name MiniCPM5-16A3`, bf16, max-model-len 16384, max-num-seqs
64, gpu-mem-util 0.90, trust-remote-code, generation-config vllm, port 18190,
container `c610-m1-vllm`, READY ~280 s.

**TP4 is BLOCKED by a stock-image bug** (recorded, not worked around):
`/opt/vllm_minicpm5/vllm_minicpm5/model.py` mishandles the gated-attention
qkv split when kv heads (2) < TP ranks (4) — `key.view(-1, 1, 128)` fails on
192 elements in `_dummy_run` during capture (log lines 127–200 of
`m1_vllm_serve.log`; capture-independent, so enforce-eager would not help).
Baseline therefore runs **TP2 on cards 0–1** (kvh 2 → 1/rank, integral); the
shim leg (M3/M4) targets **TP2 for a same-TP pair**, TP4 recorded as a
stretch pending an upstream model.py fix.

### i128-output shape: P64 × N64, 128-in/128-out, ignore-eos, bf16

| run | wall (s) | output tok/s | TTFT p50 (ms) | TTFT p95 | success | errors |
|---|---|---|---|---|---|---|
| run1 (warm-up) | 75.303 | 108.787 | 10,983 | 18,598 | 64/64 | 0 |
| run2 | 70.542 | 116.129 | 8,471 | 16,069 | 64/64 | 0 |
| run3 | 70.472 | 116.245 | 8,465 | 16,071 | 64/64 | 0 |

- **Variance gate: PASS on runs 2–3** (Δ = 0.10%, well inside ±3%); run1 is
  retained and labeled warm-up (its elevated TTFTs are the visible cause).
- **Locked reference: 116.2 tok/s output throughput** (P64 × 128-token
  completions, client-side wall accounting, stdlib client
  `client_bench.py` schema `qwen3-8b-vllm-repro-client-1`).
- Cosmetic note: the client's embedded `case_id` string still reads
  "Qwen3-8B…tp4" (label only; the measured shape env overrides it) — recorded
  as-is, fix queued for the client.

## 3. Model facts pinned for M2/M3 (from config.json + this boot)

28 layers (first dense, 27 MoE) · hidden 2048 · 32 q heads / **2 kv heads**
(head_dim 128; TP4 ⇒ kv replication — see the blocker above) ·
intermediate 8192 (dense) / moe_intermediate 512 · **160 routed + 1 shared
expert, 16 active/tok**, routed_scaling_factor 3.66 · `use_gated_attention:
true` · longrope (131072 ctx) · vocab 130560 · bf16 · custom code
(`modeling_minicpm.py`, trust-remote-code) · stock vllm model file at
`/opt/vllm_minicpm5/vllm_minicpm5/model.py` inside the image = the M2
vendoring source.

## 4. Artifacts

`artifacts/c610/minicpm5/m1/`: bench-run{1,2,3}.json · m1_reshard_manifest.json
(2.7 MB, per-tensor hashes) · m1_vllm_serve.log (incl. the TP4 blocker
traceback) · dlsmi at/after teardown (all 4 GPUs back to 289 MiB baseline) ·
vllm-logs-tail.txt. Scripts: `runner-m1-reshard.sh`, `m1-reshard.py`,
`runner-m1-vllm.sh` (TP arg), `poll-m1.sh`, `bench-m1.sh`, `teardown-m1.sh`.

## 5. Next

M2 — vendor `/opt/vllm_minicpm5/vllm_minicpm5/model.py` (pristine copy +
v3 flip per M8 rules), teach the surface gate the minicpm5 key map, boot the
shim → decline → NI-ledger TODO list, lock the M3 work breakdown.
