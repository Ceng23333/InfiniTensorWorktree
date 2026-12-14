# STATUS — M3 coherence debug, round 1 (this session) — 2026-12-14

Plan: PLAN-C610-minicpm5-shim-campaign-20261214.md (M3, refined R1) · base:
refined series 0001..0009 + M3-WIP runtime tree. Goal: explain why the shim's
minicpm5 output is incoherent while the stock stack serves it.

## Established (evidence-backed)

1. **Checkpoint/reshard/tokenizer/template are VALID**: the native vLLM M1
   image, chat path, serves the `-st` checkpoint coherently (gated thinking
   reasoning, correct facts) — oracle text archived via m3-oracle-query.sh.
2. **Weights load exactly**: row-level fingerprints match the checkpoint for
   dense gate/up (L0 halves), gated q_proj (L0 halves), MoE experts (e3),
   shared expert, and the router bias (sum 14770.9883 = checkpoint, and the
   bias IS genuinely ~92.3±0.02/expert — model-trained, not a load bug).
3. **The rank slices are swapped-but-symmetric**: rank0 holds checkpoint
   half2, rank1 half1 (exact match). For GQA pairing (q16-31↔kv1 on rank0,
   q0-15↔kv0 on rank1) and the intermediate split this is mathematically
   identical output — heads swapped between cards, not a bug.
4. **Tokenization/template correct**: the IL server's 15-token template ids ==
   HF reference ids exactly; positions 0..N sane; greedy_argmax takes the
   last row correctly.
5. **L0 (dense layer) matches CPU fp32 ground truth to 0.5-1.3%**: residual
   std 0.02797 vs 0.02784, attnIN std 0.838 vs 0.8393, attn out 0.4414 vs
   0.4357 (m3-cpuref.py, hand-written eager reference — no transformers).

## Root-cause candidates ELIMINATED

Serve-surface gate, config resolution, model binding, loader slicing (all
markers), router semantics (HF-exact verified vs modeling_minicpm.py),
attention packing (HF chunk semantics), GQA expand at KVH=1, rope registry
(short branch verified), sampling/greedy path, template application
(add_chat_request hard-wires apply_chat_template=True), BOS presence (P16
tested: no effect), dtype flow (bf16 experts/fp32 accumulate verified).

## Defects FOUND and FIXED (in the runtime tree, staged this round)

- **P14** (IL server `inference_server.py`): the server ALWAYS defined
  `enable_thinking` (env default 0 → False), so the minicpm5 chat template
  PRE-APPENDED think tokens — `[8,9]`=`<think></think>` (17-token prompt) or
  `[8]`=`<think>` (16). The stock model only behaves when it GENERATES
  `<think>` itself. P14 leaves it undefined unless the request sets it.
- **P15** (vendored model `_routed`): experts visited in SORTED id order —
  bf16 topk tie-breaking can differ between rank cards.
- **P15b** (vendored model MoE forward): rank 0's routing `(ids, weights)` is
  BROADCAST to all ranks before the expert loop (torch.distributed on the
  same PG as the all-reduces). With P15+P15b the run became DETERMINISTIC
  (the nondeterministic per-boot explosions — L3/L5/L7, 1e15..1e31 — stopped
  changing shape every boot).

##OPEN (the actual blocker, honestly stated)

**The shim's computed logits still diverge from a correct forward** —
deterministically: top-5 ids/vals differ from both the (partial) CPU eager
reference AND real vLLM behavior, logit scale ~2× low, residual stream grows
too slowly (L1 res_std 0.0366 vs reference 0.5026 on the same 15 ids). The
divergence is born between L0 (matches truth to 0.5%) and the logits.
Suspects ranked: (a) bridge bf16 matmul numerics on qy (L0 matched though —
0.5% — so plain matmuls are fine there); (b) something in the FIRST MoE
layer's execution path on the bridge (topk/index_add_/per-expert AR) that
CPU and vLLM don't share; (c) my instrumentation is partially blind —
branch-tensor dumps read recycled bridge memory (huge-value artifacts, e.g.
the "5.166e31" L1-mlp readings vs a clean 0.0366 residual), so several
earlier readings are void; residual + logits dumps (CPU-synced / in-place)
are trustworthy.

NOTE: the hand-written CPU reference (m3-cpuref.py) had TWO bugs found and
fixed this round (gate slice chunking; branch-vs-stream RMSNorm convention)
— its current output disagrees with real vLLM observation on the same ids,
so IT ALSO still has at least one semantic bug and is NOT yet a usable
oracle. Next round must fix the rig (compare vs vLLM chat top-ids first
token as the sanity anchor) OR instrument the vLLM stock model with the same
per-layer dumps for a direct shim-vs-stock layer trace.

## Artifacts (this round)

patch-p14.sh, patch-p16.sh (llm.py BOS knob, INFINI_PREPEND_BOS, no effect),
patch-q2tp-dbg.sh, m3-oracle-*.sh, m3-shim-probe2.sh, m3-shim-think.sh,
m3-cpuref*.py/sh, m3-ckpt-*.py/sh, m3-tok-check*.py/sh, m3-*check*.sh,
runner-m3-oracle.sh, runner-m3-ilnative.sh (IL native TP2 does NOT boot on
C610: InfiniCCL infinicclGetUniqueId fails — result 8, independent of
iface; recorded), m3-boot-dbg.sh (M3DBG2 + INFINI_PREPEND_BOS envs).

## Next round (attack order)

1. Sanity-anchor the CPU rig against vLLM chat's REAL first token (obtain
   vLLM chat input ids via `return_token_ids` ext or a logged prompt; feed
   the rig the EXACT ids; require top-1 match).
2. Once anchored: layer-wise bisect shim vs rig from L1 on (CPU-synced
   residual dumps are trustworthy).
3. Re-audit `_routed`'s `index_add_` and the per-expert AR path on the qy
   bridge with a 2-rank synthetic (constant inputs) — the only shim-only op
   chain left unverified.
4. If (3) is clean and the rig anchors: the divergence is real shim numerics
   — escalate to the vendor with the layer trace.

## Round 2 addendum (same day, later) — the investigation narrows

- **P16 was in the WRONG function**: the server uses the ASYNC
  `AsyncLLMEngine.add_request` (llm.py ~line 1082), not the sync
  `generate()` (~line 691) that P16 patched. P16b applies the same
  env-gated BOS prepend at the async site — verified reaching the model
  (ids start `[0, 130072, ...]`). **BOS made no difference to coherence.**
- **Bridge matmul exonerated**: qy-device bf16 matmul vs CPU fp32 on the
  same data: rel-err mean 0.5% / p95 1.8% — identical to CPU bf16
  (m3-bridge-audit.py). Numerics of plain matmuls are NOT the defect.
- **KV pool verified at L1**: active-slice gathered keys/values healthy
  (kh16_std 3.2-3.8, vh16 up to 6.9, q_std ~1.0-1.3) — the write/gather/
  table path works for every layer (FF_DBG_ATTN=1 + extended stats).
- **The real residual divergence, valid dumps only**: L0 res_std 0.0280
  (shim) vs 0.0279 (rig) — match. L1 res_std **0.0366 vs 0.5026** —
  the shim's L1 attention+MoE contribution is ~14x under truth. Shim L1
  attention internals: inputs healthy, raw attention out std 0.59-0.94,
  gates 0.0152-0.0198 (rig L1 gates 0.0613), post-o_proj std 0.0267.
- **Dump-hazard recorded**: facade-wrapped branch tensors read via
  `.to_torch()` AFTER their torch owner is freed return recycled-buffer
  garbage (the 5e31-class readings). Only CPU-synced (`.cpu()` before
  stats) or in-place (logits topk before any free) reads are trustworthy.
  The CPU rig's own trajectory also disagrees with the real vLLM
  observation on identical ids, so the rig is NOT yet a validated oracle —
  anchoring it (or instrumenting the stock model) is prerequisite to
  calling the shim broken.

## Round 3 addendum — the oracle anchored, the shim-vs-stock table, the wall

- **vLLM chat's REAL input ids secured** (patched `chat_completion/serving.py`
  in the oracle to print them): **exactly the 15-token template ids —
  [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581, 111381, 47,
  130073, 130072, 130071] — no BOS, no think tokens.** Identical to the
  shim's P14-era input. Input composition is definitively NOT the defect.
- **BOS hypothesis dead** (P16/P16b): prepending id 0 at the ASYNC
  add_request site (the one the server uses — P16's sync site was dead
  code) changed nothing.
- **Bridge matmul exonerated**: qy bf16 vs CPU fp32, rel-err 0.5%/1.8% —
  identical to CPU bf16.
- **KV pool verified at L1**: active-slice keys/values healthy
  (kh16_std 3.2-3.8); append/gather/table correct for every layer.
- **The stock's per-layer residual trace captured** (STOCKDBG, 15 ids,
  torch-native = trustworthy): 0.0144, 0.0243, 0.0884, 0.1424, 0.3346,
  0.5094, 0.5218, 0.7017, 1.467, 1.763, then a PLATEAU 1.65-1.95 (L10-21),
  ending 3.073.
- **The shim's trace (CPU-synced, 15 ids)**: 0.028, 0.0366, 0.254, 0.567,
  0.68, 0.84 — **1.5-4x ABOVE the stock through the early MoE layers**
  (worst at L3, 4x), with a deterministic huge-value artifact at L6.
- **Dump-hazard confirmed as the artifact source**: facade-wrapped branch
  tensors read after their torch storage is recycled return garbage (the
  huge "explosion" readings); CPU-synced residual reads matched the stock
  at L0 (0.5%) but are ALSO suspect deeper (the facade reuses the residual
  buffer across layers — identical dump values on consecutive layers prove
  stale-buffer reads).
- **Structural audit vs the stock is CLEAN everywhere**: attention packing,
  gate placement (fp32 sigmoid after attention), router (GateLinear +
  e_score_correction_bias, fp32), MoE combine (fp32 accumulate + shared
  add), rope (vLLM Phi3LongRoPE formula == the vendored formula for short
  prompts, base 10000, short==long factors), tie_word_embeddings off,
  branch-norm/residual conventions — ALL match.

## Round 4 addendum — the divergence localized to the MoE output (~1.5x)

- **The stock's attention internals captured** (ATTNDBG + dl-component dumps,
  BOS-16 anchor): L0/L1/L2 raw attention output (pre-gate) reads EXACTLY
  0.0 — diagnosed as **stream-async stale reads of the qy attention kernel's
  output** (the kernel lands later on another stream; D2H without stream
  sync reads pre-kernel zeros). The stock's coherent output proves its real
  attention is NOT zero — the zeros are instrumentation artifacts.
- **Gate stats are REAL though** (computed pre-kernel): stock gatesig L0
  0.019-0.023, **L1 0.40 (!!)**, L2 0.08 — per-layer varied, matching the
  shim at L0 (0.021 ✓) but NOT at L1 (shim 0.0177 = 23x under stock 0.40).
- **L1 attention input (x) fingerprint**: stock x_std 0.917 absmax 16.25;
  rig 1.184/25.44; shim 1.373/24.75 — **three different values**; the
  stock's is the coherent one. The stock's L0 res_std 0.0144 vs shim 0.0280
  (2x) and rig 0.0279 (2x) — **the stock is the outlier AND the coherent
  one — the divergence starts at L0's MLP/attention contributions.**
- **L0 MLP branch fingerprint**: stock absmax 0.2734/std 0.01683 — **the
  shim's tainted read (0.2637) actually MATCHES the stock (3.7%)**, while
  the rig's fp32 value (0.4807) is 1.8x OFF — **the rig's L0 MLP is wrong**
  (the rig is formally disqualified as an oracle).
- **L1 MoE output fingerprint**: stock moeOUT absmax 1.023/std 0.0854 vs
  shim combined (routed 0.4667 + shared 1.555) — **the shim's MoE output
  runs ~1.5x above the stock** — the same systematic factor seen in the
  residual table. THE 1.5x OVER-CONTRIBUTION IS LOCALIZED TO THE MoE
  OUTPUT (routed and/or shared), with correct weights, correct routing
  convention, and clean bridge matmuls.
- **Oracle lifecycle hazard**: the oracle container exits after ~1 probe
  when D2H-heavy dumps run inside generation; recovered via docker start +
  the idempotent docker-cp patch (m3-stock-patch-full.py). ATTNDBG dumps
  of async kernel outputs read stale zeros — never D2H without stream
  sync.

## Round 9 addendum — P20 (owner-hold) did NOT fix it; the gates MATCH the HF truth

- **P20 (from_torch owner-hold) applied and tested**: still garbage
  (a different pattern — the torch-side storage lifetime was NOT the
  root cause, or not the only one).
- **NEW VALIDATED FINDING — the gates match the HF ground truth at L0
  AND L1** (same 15 ids, both trustworthy reads):
  - L0: HF gsig 0.0207/gpre −4.016/x 0.8394 — shim 0.0213, gpre −4-ish,
    0.8393 ✓✓
  - L1: HF gsig 0.0161/gpre −4.249/x_std 1.3733 — shim gpre −4-ish,
    x_std 1.3733 ✓✓
  **The gate path (q_proj slice, the normed input, the sigmoid) is
  CORRECT through L1.**
- The stock's L1 gpre (−0.46) differs because ITS input includes
  BOS+512-padding — not comparable; the HF-15 is the comparable truth.
- **The remaining comparison: the L1 attention OUTPUT (post-gate
  post-o_proj) — HF vs shim.** The shim's a_L1 ≈ 0.0267-std (post-o,
  from the res accounting); the HF's a_L1 = dumpable by extending the
  HFDBG patch one line (the attn_output after the attention_interface
  call). If they differ → the attention VALUES (softmax/V path) are the
  defect; if they match → the defect is in how a feeds the residual.

## Round 10 addendum — the complete HF component table; the shim matches at L0-L1 attention; the MLP dump anomaly

- **The complete HF component table** (the model's own code, trustworthy
  reads, 15 ids): L0 gsig 0.0207/gpre −4.016/x 0.8394/13.56 (x0
  [-0.0371, 0.0659, 0.6289, 0.2578]) / ATTNG (post-gate pre-o) 0.3535/
  0.01484; L1 gsig 0.0161/gpre −4.249/x 1.373/24.75 (x0 [-0.0053,
  -0.2344, 0.1885, 0.2715]) / ATTNG 0.2676/0.01402; L2 gsig 0.0245/x
  1.215/32.75 / ATTNG 0.4277/0.01722.
- **The shim matches at EVERY probed point**: L0 gates 0.0213 ✓, x
  0.8393/13.62 (x0 IDENTICAL) ✓, post-gate (derived) ~0.013 ✓, post-o
  0.4414/0.0205 ✓; L1 gates 0.0152-0.0198 ✓, x 1.3733/24.75 (x0
  IDENTICAL) ✓.
- **The full stream after L0**: HF 0.0331/0.6797 vs shim FULL0
  0.0258/0.2554 — 28% — with the attention, embedding, and gates
  verified, THE L0 MLP BRANCH IS THE DISCRIMINATOR: stock 0.2734-absmax
  (torch-native ✓), shim (tainted read) 0.2637, rig fp32 0.4807.
- **The MLPDBG (the shim-side... no — the HF-side decoder-layer MLP
  dump) anomalously does not print** despite being verifiably present in
  the executing file (the attention's dumps in the same file fire; the
  decoder forward confirmed executing via 28× entry prints). Not
  determined remotely.
- **P20 (the from_torch owner-hold) tested**: did not fix the garbage.

## Next round

1. Fix the MLP dump non-printing (insert inside the MLP module itself
   rather than the decoder layer).
2. Complete the L0/L1/L2 MLP-branch fingerprints (HF vs shim vs stock).
3. Attribute the FULL0 28% gap; fix or escalate with the complete
   package (the traces + the exonerations + this table).
