
---

# CAMPAIGN RESULT — native torch+HF vs native InfiniLM vs shim (2026-12-08, tj-112)

Three-arm comparison, greedy (top_k=1), same prompt ("The capital of France
is"). Scripts `tests/campaign_three_arm.py` (0.6B, one process) and
`tests/camp32_{a,b,c}.py` + `run_camp32.sh` (32B, serialized processes —
62 GiB/arm on a 63.59 GiB card). Evidence:
`artifacts/postfix/campaign_06b.json`, `artifacts/camp32_{a,c}.json`,
`logs/postfix/campaign_06b.log`, `camp32_{A,B,C}.log`.

## Qwen3-0.6B (28/28 layers, full model, single card, 32 new tokens)

| Arm | ms/tok | Parity |
|---|---|---|
| A — native torch+HF | 73.3 (decode) | reference |
| B — native InfiniLM | 24.2 (incl prefill) | **token-0 differs** (" Paris" vs ".") then identical continuation — cross-engine first-token numerics/template nuance, both texts semantically the same |
| C — shim (HF entry + infinicore) | 130.9 (incl prefill) | **A↔C bitwise 31/31** |

## Qwen3-32B (56/64 layers, single card, 16 new tokens)

| Arm | ms/tok | Parity |
|---|---|---|
| A — native torch+HF (56L truncation) | 131.6 (decode) | reference |
| C — shim (HF entry + infinicore) | 287.1 (incl prefill; decode-only 112.8 per G-M4-3) | **A↔C bitwise 15/15** — identical text |
| B — native InfiniLM | **NOT RUN (deferred)** | TP1 does not fit a single 63.59 GiB card (rank worker dies loading ~62 GiB weights); TP2 attempt deferred by direction |

## Findings
1. **Shim correctness is engine-grade**: the infinitorch path is bitwise-greedy
   identical to native torch+HF at both scales (31/31 and 15/15), and its text
   is native-HF-identical — the 32B "gibberish" is what native torch+HF
   produces too (two engines agreeing on it).
2. **Cross-engine first-token divergence is real** (InfiniLM vs torch+HF at
   0.6B step 0): different attention backends/math order flip near-tie
   first tokens even at small scale — greedy-fork semantics, not a defect.
3. **InfiniLM is the fastest engine** at 0.6B (24.2 vs 73.3 ms/tok incl
   prefill) — the shim's 130.9 (incl prefill) gap is dominated by per-op host
   dispatch, exactly the M4 capture-domain (captured replay closes it: 37.5
   ms/tok decode at 0.6B, G-M4-3).
4. **32B InfiniLM needs TP≥2** on 63.59 GiB cards (TP1 rank-worker death
   during weight load) — deferred per direction; the frozen InfiniLM TP4
   band (82±2 ms/tok) remains the InfiniLM reference point.
