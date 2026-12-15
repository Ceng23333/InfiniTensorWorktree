# STATUS 鈥?M3 coherence debug, round 1 (this session) 鈥?2026-12-14

Plan: PLAN-C610-minicpm5-shim-campaign-20261214.md (M3, refined R1) 路 base:
refined series 0001..0009 + M3-WIP runtime tree. Goal: explain why the shim's
minicpm5 output is incoherent while the stock stack serves it.

## Established (evidence-backed)

1. **Checkpoint/reshard/tokenizer/template are VALID**: the native vLLM M1
   image, chat path, serves the `-st` checkpoint coherently (gated thinking
   reasoning, correct facts) 鈥?oracle text archived via m3-oracle-query.sh.
2. **Weights load exactly**: row-level fingerprints match the checkpoint for
   dense gate/up (L0 halves), gated q_proj (L0 halves), MoE experts (e3),
   shared expert, and the router bias (sum 14770.9883 = checkpoint, and the
   bias IS genuinely ~92.3卤0.02/expert 鈥?model-trained, not a load bug).
3. **The rank slices are swapped-but-symmetric**: rank0 holds checkpoint
   half2, rank1 half1 (exact match). For GQA pairing (q16-31鈫攌v1 on rank0,
   q0-15鈫攌v0 on rank1) and the intermediate split this is mathematically
   identical output 鈥?heads swapped between cards, not a bug.
4. **Tokenization/template correct**: the IL server's 15-token template ids ==
   HF reference ids exactly; positions 0..N sane; greedy_argmax takes the
   last row correctly.
5. **L0 (dense layer) matches CPU fp32 ground truth to 0.5-1.3%**: residual
   std 0.02797 vs 0.02784, attnIN std 0.838 vs 0.8393, attn out 0.4414 vs
   0.4357 (m3-cpuref.py, hand-written eager reference 鈥?no transformers).

## Root-cause candidates ELIMINATED

Serve-surface gate, config resolution, model binding, loader slicing (all
markers), router semantics (HF-exact verified vs modeling_minicpm.py),
attention packing (HF chunk semantics), GQA expand at KVH=1, rope registry
(short branch verified), sampling/greedy path, template application
(add_chat_request hard-wires apply_chat_template=True), BOS presence (P16
tested: no effect), dtype flow (bf16 experts/fp32 accumulate verified).

## Defects FOUND and FIXED (in the runtime tree, staged this round)

- **P14** (IL server `inference_server.py`): the server ALWAYS defined
  `enable_thinking` (env default 0 鈫?False), so the minicpm5 chat template
  PRE-APPENDED think tokens 鈥?`[8,9]`=`<think></think>` (17-token prompt) or
  `[8]`=`<think>` (16). The stock model only behaves when it GENERATES
  `<think>` itself. P14 leaves it undefined unless the request sets it.
- **P15** (vendored model `_routed`): experts visited in SORTED id order 鈥?  bf16 topk tie-breaking can differ between rank cards.
- **P15b** (vendored model MoE forward): rank 0's routing `(ids, weights)` is
  BROADCAST to all ranks before the expert loop (torch.distributed on the
  same PG as the all-reduces). With P15+P15b the run became DETERMINISTIC
  (the nondeterministic per-boot explosions 鈥?L3/L5/L7, 1e15..1e31 鈥?stopped
  changing shape every boot).

##OPEN (the actual blocker, honestly stated)

**The shim's computed logits still diverge from a correct forward** 鈥?deterministically: top-5 ids/vals differ from both the (partial) CPU eager
reference AND real vLLM behavior, logit scale ~2脳 low, residual stream grows
too slowly (L1 res_std 0.0366 vs reference 0.5026 on the same 15 ids). The
divergence is born between L0 (matches truth to 0.5%) and the logits.
Suspects ranked: (a) bridge bf16 matmul numerics on qy (L0 matched though 鈥?0.5% 鈥?so plain matmuls are fine there); (b) something in the FIRST MoE
layer's execution path on the bridge (topk/index_add_/per-expert AR) that
CPU and vLLM don't share; (c) my instrumentation is partially blind 鈥?branch-tensor dumps read recycled bridge memory (huge-value artifacts, e.g.
the "5.166e31" L1-mlp readings vs a clean 0.0366 residual), so several
earlier readings are void; residual + logits dumps (CPU-synced / in-place)
are trustworthy.

NOTE: the hand-written CPU reference (m3-cpuref.py) had TWO bugs found and
fixed this round (gate slice chunking; branch-vs-stream RMSNorm convention)
鈥?its current output disagrees with real vLLM observation on the same ids,
so IT ALSO still has at least one semantic bug and is NOT yet a usable
oracle. Next round must fix the rig (compare vs vLLM chat top-ids first
token as the sanity anchor) OR instrument the vLLM stock model with the same
per-layer dumps for a direct shim-vs-stock layer trace.

## Artifacts (this round)

patch-p14.sh, patch-p16.sh (llm.py BOS knob, INFINI_PREPEND_BOS, no effect),
patch-q2tp-dbg.sh, m3-oracle-*.sh, m3-shim-probe2.sh, m3-shim-think.sh,
m3-cpuref*.py/sh, m3-ckpt-*.py/sh, m3-tok-check*.py/sh, m3-*check*.sh,
runner-m3-oracle.sh, runner-m3-ilnative.sh (IL native TP2 does NOT boot on
C610: InfiniCCL infinicclGetUniqueId fails 鈥?result 8, independent of
iface; recorded), m3-boot-dbg.sh (M3DBG2 + INFINI_PREPEND_BOS envs).

## Next round (attack order)

1. Sanity-anchor the CPU rig against vLLM chat's REAL first token (obtain
   vLLM chat input ids via `return_token_ids` ext or a logged prompt; feed
   the rig the EXACT ids; require top-1 match).
2. Once anchored: layer-wise bisect shim vs rig from L1 on (CPU-synced
   residual dumps are trustworthy).
3. Re-audit `_routed`'s `index_add_` and the per-expert AR path on the qy
   bridge with a 2-rank synthetic (constant inputs) 鈥?the only shim-only op
   chain left unverified.
4. If (3) is clean and the rig anchors: the divergence is real shim numerics
   鈥?escalate to the vendor with the layer trace.

## Round 2 addendum (same day, later) 鈥?the investigation narrows

- **P16 was in the WRONG function**: the server uses the ASYNC
  `AsyncLLMEngine.add_request` (llm.py ~line 1082), not the sync
  `generate()` (~line 691) that P16 patched. P16b applies the same
  env-gated BOS prepend at the async site 鈥?verified reaching the model
  (ids start `[0, 130072, ...]`). **BOS made no difference to coherence.**
- **Bridge matmul exonerated**: qy-device bf16 matmul vs CPU fp32 on the
  same data: rel-err mean 0.5% / p95 1.8% 鈥?identical to CPU bf16
  (m3-bridge-audit.py). Numerics of plain matmuls are NOT the defect.
- **KV pool verified at L1**: active-slice gathered keys/values healthy
  (kh16_std 3.2-3.8, vh16 up to 6.9, q_std ~1.0-1.3) 鈥?the write/gather/
  table path works for every layer (FF_DBG_ATTN=1 + extended stats).
- **The real residual divergence, valid dumps only**: L0 res_std 0.0280
  (shim) vs 0.0279 (rig) 鈥?match. L1 res_std **0.0366 vs 0.5026** 鈥?  the shim's L1 attention+MoE contribution is ~14x under truth. Shim L1
  attention internals: inputs healthy, raw attention out std 0.59-0.94,
  gates 0.0152-0.0198 (rig L1 gates 0.0613), post-o_proj std 0.0267.
- **Dump-hazard recorded**: facade-wrapped branch tensors read via
  `.to_torch()` AFTER their torch owner is freed return recycled-buffer
  garbage (the 5e31-class readings). Only CPU-synced (`.cpu()` before
  stats) or in-place (logits topk before any free) reads are trustworthy.
  The CPU rig's own trajectory also disagrees with the real vLLM
  observation on identical ids, so the rig is NOT yet a validated oracle 鈥?  anchoring it (or instrumenting the stock model) is prerequisite to
  calling the shim broken.

## Round 3 addendum 鈥?the oracle anchored, the shim-vs-stock table, the wall

- **vLLM chat's REAL input ids secured** (patched `chat_completion/serving.py`
  in the oracle to print them): **exactly the 15-token template ids 鈥?  [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581, 111381, 47,
  130073, 130072, 130071] 鈥?no BOS, no think tokens.** Identical to the
  shim's P14-era input. Input composition is definitively NOT the defect.
- **BOS hypothesis dead** (P16/P16b): prepending id 0 at the ASYNC
  add_request site (the one the server uses 鈥?P16's sync site was dead
  code) changed nothing.
- **Bridge matmul exonerated**: qy bf16 vs CPU fp32, rel-err 0.5%/1.8% 鈥?  identical to CPU bf16.
- **KV pool verified at L1**: active-slice keys/values healthy
  (kh16_std 3.2-3.8); append/gather/table correct for every layer.
- **The stock's per-layer residual trace captured** (STOCKDBG, 15 ids,
  torch-native = trustworthy): 0.0144, 0.0243, 0.0884, 0.1424, 0.3346,
  0.5094, 0.5218, 0.7017, 1.467, 1.763, then a PLATEAU 1.65-1.95 (L10-21),
  ending 3.073.
- **The shim's trace (CPU-synced, 15 ids)**: 0.028, 0.0366, 0.254, 0.567,
  0.68, 0.84 鈥?**1.5-4x ABOVE the stock through the early MoE layers**
  (worst at L3, 4x), with a deterministic huge-value artifact at L6.
- **Dump-hazard confirmed as the artifact source**: facade-wrapped branch
  tensors read after their torch storage is recycled return garbage (the
  huge "explosion" readings); CPU-synced residual reads matched the stock
  at L0 (0.5%) but are ALSO suspect deeper (the facade reuses the residual
  buffer across layers 鈥?identical dump values on consecutive layers prove
  stale-buffer reads).
- **Structural audit vs the stock is CLEAN everywhere**: attention packing,
  gate placement (fp32 sigmoid after attention), router (GateLinear +
  e_score_correction_bias, fp32), MoE combine (fp32 accumulate + shared
  add), rope (vLLM Phi3LongRoPE formula == the vendored formula for short
  prompts, base 10000, short==long factors), tie_word_embeddings off,
  branch-norm/residual conventions 鈥?ALL match.

## Round 4 addendum 鈥?the divergence localized to the MoE output (~1.5x)

- **The stock's attention internals captured** (ATTNDBG + dl-component dumps,
  BOS-16 anchor): L0/L1/L2 raw attention output (pre-gate) reads EXACTLY
  0.0 鈥?diagnosed as **stream-async stale reads of the qy attention kernel's
  output** (the kernel lands later on another stream; D2H without stream
  sync reads pre-kernel zeros). The stock's coherent output proves its real
  attention is NOT zero 鈥?the zeros are instrumentation artifacts.
- **Gate stats are REAL though** (computed pre-kernel): stock gatesig L0
  0.019-0.023, **L1 0.40 (!!)**, L2 0.08 鈥?per-layer varied, matching the
  shim at L0 (0.021 鉁? but NOT at L1 (shim 0.0177 = 23x under stock 0.40).
- **L1 attention input (x) fingerprint**: stock x_std 0.917 absmax 16.25;
  rig 1.184/25.44; shim 1.373/24.75 鈥?**three different values**; the
  stock's is the coherent one. The stock's L0 res_std 0.0144 vs shim 0.0280
  (2x) and rig 0.0279 (2x) 鈥?**the stock is the outlier AND the coherent
  one 鈥?the divergence starts at L0's MLP/attention contributions.**
- **L0 MLP branch fingerprint**: stock absmax 0.2734/std 0.01683 鈥?**the
  shim's tainted read (0.2637) actually MATCHES the stock (3.7%)**, while
  the rig's fp32 value (0.4807) is 1.8x OFF 鈥?**the rig's L0 MLP is wrong**
  (the rig is formally disqualified as an oracle).
- **L1 MoE output fingerprint**: stock moeOUT absmax 1.023/std 0.0854 vs
  shim combined (routed 0.4667 + shared 1.555) 鈥?**the shim's MoE output
  runs ~1.5x above the stock** 鈥?the same systematic factor seen in the
  residual table. THE 1.5x OVER-CONTRIBUTION IS LOCALIZED TO THE MoE
  OUTPUT (routed and/or shared), with correct weights, correct routing
  convention, and clean bridge matmuls.
- **Oracle lifecycle hazard**: the oracle container exits after ~1 probe
  when D2H-heavy dumps run inside generation; recovered via docker start +
  the idempotent docker-cp patch (m3-stock-patch-full.py). ATTNDBG dumps
  of async kernel outputs read stale zeros 鈥?never D2H without stream
  sync.

## Round 9 addendum 鈥?P20 (owner-hold) did NOT fix it; the gates MATCH the HF truth

- **P20 (from_torch owner-hold) applied and tested**: still garbage
  (a different pattern 鈥?the torch-side storage lifetime was NOT the
  root cause, or not the only one).
- **NEW VALIDATED FINDING 鈥?the gates match the HF ground truth at L0
  AND L1** (same 15 ids, both trustworthy reads):
  - L0: HF gsig 0.0207/gpre 鈭?.016/x 0.8394 鈥?shim 0.0213, gpre 鈭?-ish,
    0.8393 鉁撯湏
  - L1: HF gsig 0.0161/gpre 鈭?.249/x_std 1.3733 鈥?shim gpre 鈭?-ish,
    x_std 1.3733 鉁撯湏
  **The gate path (q_proj slice, the normed input, the sigmoid) is
  CORRECT through L1.**
- The stock's L1 gpre (鈭?.46) differs because ITS input includes
  BOS+512-padding 鈥?not comparable; the HF-15 is the comparable truth.
- **The remaining comparison: the L1 attention OUTPUT (post-gate
  post-o_proj) 鈥?HF vs shim.** The shim's a_L1 鈮?0.0267-std (post-o,
  from the res accounting); the HF's a_L1 = dumpable by extending the
  HFDBG patch one line (the attn_output after the attention_interface
  call). If they differ 鈫?the attention VALUES (softmax/V path) are the
  defect; if they match 鈫?the defect is in how a feeds the residual.

## Round 10 addendum 鈥?the complete HF component table; the shim matches at L0-L1 attention; the MLP dump anomaly

- **The complete HF component table** (the model's own code, trustworthy
  reads, 15 ids): L0 gsig 0.0207/gpre 鈭?.016/x 0.8394/13.56 (x0
  [-0.0371, 0.0659, 0.6289, 0.2578]) / ATTNG (post-gate pre-o) 0.3535/
  0.01484; L1 gsig 0.0161/gpre 鈭?.249/x 1.373/24.75 (x0 [-0.0053,
  -0.2344, 0.1885, 0.2715]) / ATTNG 0.2676/0.01402; L2 gsig 0.0245/x
  1.215/32.75 / ATTNG 0.4277/0.01722.
- **The shim matches at EVERY probed point**: L0 gates 0.0213 鉁? x
  0.8393/13.62 (x0 IDENTICAL) 鉁? post-gate (derived) ~0.013 鉁? post-o
  0.4414/0.0205 鉁? L1 gates 0.0152-0.0198 鉁? x 1.3733/24.75 (x0
  IDENTICAL) 鉁?
- **The full stream after L0**: HF 0.0331/0.6797 vs shim FULL0
  0.0258/0.2554 鈥?28% 鈥?with the attention, embedding, and gates
  verified, THE L0 MLP BRANCH IS THE DISCRIMINATOR: stock 0.2734-absmax
  (torch-native 鉁?, shim (tainted read) 0.2637, rig fp32 0.4807.
- **The MLPDBG (the shim-side... no 鈥?the HF-side decoder-layer MLP
  dump) anomalously does not print** despite being verifiably present in
  the executing file (the attention's dumps in the same file fire; the
  decoder forward confirmed executing via 28脳 entry prints). Not
  determined remotely.
- **P20 (the from_torch owner-hold) tested**: did not fix the garbage.

## Next round

1. Fix the MLP dump non-printing (insert inside the MLP module itself
   rather than the decoder layer).
2. Complete the L0/L1/L2 MLP-branch fingerprints (HF vs shim vs stock).
3. Attribute the FULL0 28% gap; fix or escalate with the complete
   package (the traces + the exonerations + this table).

## Round 13 addendum (2026-12-15) 鈥?the front-layer gap CLOSED to its birth op

**TP1 question answered (the session's originating ask)**: the logit/head-layer
gap at TP=1 has NEVER been validated and CANNOT be on C610 鈥?the single TP1
attempt (runner-m3-tp1.sh, log archived 2026-12-14 19:00) died with CUDA OOM
during expert Linear construction (16.39 GiB PyTorch-allocated of 32 GiB,
23.56 MiB free; 30 GB bf16 weights + ~15.6 GiB qy runtime context exceed one
card). All front-layer validations are TP2, with the HF CPU oracle as the
TP1-equivalent full-model reference.

**Probe-input correction**: the "anchored 15-token ids" belong to the FRANCE
prompt ('Q: What is the capital of France? A:' 鈫?15 ids); m3-coherence.sh's
'15+27' prompt 鈫?14 ids. Cross-run comparisons that mixed the two prompts are
void. This round re-ran everything on the FRANCE ids (m3-probe-fr.sh).

**Instance-level forward wrapping BREAKS the HF model** (hfmlp v1): wrapping
self_attn.forward on the live instance silently dropped the gated-attention
gate (attention branch read 0.84-std vs true 0.015) and failed the anchor
(logits [97401..]@8.38). MLP-only instance wraps are SAFE (hfmlp2/3 both
reproduce the anchor [220, 25, 79029, 130063, 6318]@18.62). Attention truth
is obtained exactly by subtraction: attn = layer_OUT 鈭?layer_IN 鈭?MLP_branch.

**THE COMPLETE SAME-INPUT COMPONENT TABLE (France 15 ids, all
CPU-synced/trustworthy, both ranks identical on the shim):**

| component | HF (truth) | shim | verdict |
|---|---|---|---|
| L0 embed | 0.01649/0.07031 x0 IDENTICAL | same | 鉁撯湏 |
| L0 attn branch | 0.4416/0.02349 | 0.4414/0.02351 | 鉁撯湏 |
| L0 MLP branch (dense) | 0.2637/0.01724 x0=[0.0073,-0.0491,0.001,-0.0027] | 0.2637/0.01723 x0 match | 鉁撯湏 鈥?the round-12 discriminator is CLOSED: shim L0 correct |
| L0 FULL | 0.03308/0.6797 | 0.03307/0.6816 | 鉁撯湏 |
| L1 attnIN | 1.3733/24.75 x0 IDENTICAL | 1.373/24.75 | 鉁撯湏 |
| L1 attn branch | 0.4487/0.02645 | 0.4453/0.02651 | 鉁撯湏 |
| L1 MoE input (post-LN) | 0.2235/0.9492 x0 match | 0.2234/0.9375 | 鉁?|
| L1 routing row0 | 15/16 experts shared, w[3]=0.6558 vs 0.657; slot-16: HF 139 vs shim 129 (bf16-tie flip) | | 鉁?(near-exact) |
| **L1 ROUTED** | **0.208/0.03416 x0=[-0.033,-0.018,-0.012,-0.011]** | **0.2537; x0=[0.057,0.106,0.071,0.063]** | **鉁?DIVERGES** |
| **L1 SHARED** | **0.5898/0.02194 x0=[0.008,0.000,0.019,0.101]** | **1.047 (1.77x); x0 different signs** | **鉁?PRIMARY DIVERGENCE** |
| L1 MoE combined | 0.7969/0.03932 | 1.242/0.03046 | 鉁?|
| L1 FULL 鈫?L27 | 0.0646 鈫?6.19 steady | 0.0403 鈫?hot 鈫?bf16 overflow NaN at L22 (14-id probe boot) | 鉁?cascade |

**CONCLUSION: the coherence failure is born in L1's MoE block 鈥?its input,
routing weights (top-15), and every L0/L1-attention quantity are verified
correct, but the SHARED-expert branch returns 1.77x too much mass with
different values, and the ROUTED branch values differ beyond the one-expert
tie flip. Downstream layers cascade (the stream over-heats and overflows).**

**Infrastructure notes**: the container's /fx + /models bind mounts can go
STALE mid-life (mounts read empty while the host dir is intact; recovered by
docker rm -f + fresh boot; runners should be docker-cp'd to /tmp for
isolation). m3_boot.log is truncated by each reboot 鈥?extract before
rebooting. New tooling: m3-hfmlp2.py (MLP-wrap + attn-by-subtraction),
m3-hfmlp3.py (L1/L2 MoE gate/moe/shared decomposition), m3-probe-fr.sh,
m3-boot-dbg.sh (M3DBG2=1 boot), m3-fl2/fl3-cycle.sh, m3-decode5.py
(prompt-id decoder), vendored+compat MLPIN/q2tp-IN dumps.

## Next round (the shared/routed fix)

1. Instrument ExpertMLPShim (the shared expert) internals: per-rank gate/up/
   down activations + LOADED-WEIGHT fingerprints vs the checkpoint rows
   (round-1 fingerprints were taken pre-P-series; re-verify with CPU-synced
   reads) 鈥?test the n_shared_experts doubled-intermediate row mapping.
2. Compare per-expert routed partials for the 15 common experts (shim
   per-expert y vs HF expert(expert_input)路weight) to split the routed
   divergence from the tie flip.
3. Fix the shared/routed defect, re-probe coherence (France prompt FIRST
   request), then M3 gates 鈫?M3P 鈫?M4.

## Round 14 addendum (2026-12-15, later) 鈥?***M3 COHERENCE GATE CLOSED***

**ROOT CAUSES FOUND AND FIXED 鈥?the shim is COHERENT.**

France probe (anchored 15 ids, greedy): "鈥?think>鈥he capital of France
is Paris鈥?/think> The capital of France is Paris.<|im_end|>" 鈥?matching the
known-coherent vLLM behavior. 15+27 probe: correct reasoning AND correct
arithmetic ("10 + 20 is 30. Then the ones: 5 + 7 is 12. So 30 + 12 equals
42").

**P22 鈥?facade-output aliasing in the MoE branches (vendored model):**
`u = up_proj(x).to_torch()` aliased `g = gate_proj(x).to_torch()` 鈥?the
bridge allocator recycles the previous facade output's device buffer, so
both names viewed the same (last-written) data and `h = silu(g)*u` paired
the up-values with themselves. Evidence: g absmax == u absmax EXACTLY on
every probe (4/4), while CPU checkpoint-faithful partials differ. Fix:
`.clone()` immediately after `.to_torch()` for gate/up in BOTH the shared
branch and the `_routed` loop 鈥?the SAME materialize discipline that made
TPQwen2MLP (L0) and the attention correct. After P22: shared branch =
ckpt-faithful at vector level (g 2.219 vs 2.211, h 0.4277 vs 0.4304,
output 0.5938 vs 0.5918), and all 108 routed experts' y vectors verified
correct on-device (0/108 mismatched vs CPU).

**P23 鈥?the post-AR stream barrier (vllm_compat_il TPRowParallelLinear):**
with every per-expert partial AND post-AR value verified correct
(105/105 absmax + vector spot-checks), the accumulated `routed_out` was
still garbage 鈥?the L-syncbarrier perf change had removed the per-linear
device sync, and the AR lands on the collective's stream while consumers
(index_add_, residual adds) run on the torch stream. Fix: re-insert the
F-M8-P1-8-style barrier (`infinicore.context.sync_stream()` +
`torch.cuda.synchronize()`) after `_tp_allreduce` in TPRowParallelLinear.
After P23: routed00 = [-0.0319, -0.0165, -0.0137, -0.0094] 鈮?ckpt-faithful
[-0.032, -0.0162, -0.0138, -0.0094] 鈥?and the completion is coherent.

**Also verified along the way:** the loader's rank row-mapping is exact for
all six audited matrices (rank0=first half, rank1=second half; shared AND
routed); the routing set matches HF 15/16 (slot-16: 129 vs 139 鈥?a
last-bit card-vs-CPU topk flip on the lowest-weight expert, benign);
n_group=1/topk_group=1 defaults make group routing a no-op (the shim's
plain top-k is HF-equivalent for this model); P21 (shared consumes the
owned x_t snapshot) is semantically right and kept; the "[0, 0.0131, 0,
0.0271]" e3-y log readings were dump-side D2H read races (the payload
clone taken before the print read the correct values 鈥?the round-4
stale-read hazard again), NOT device corruption.

**Infrastructure:** the container's overlay/bind views go STALE mid-life
(execs see empty /fx, /models, or freshly-copied files vanish while the
host dir is intact; earlier writes stay readable through old handles).
Workaround: do all per-boot work (probe, docker cp, checks) in ONE cycle
script immediately after boot; keep payloads on the HOST /tmp (mount-
independent) and docker cp them into fresh containers. The host python3
(3.12.3) has no torch 鈥?CPU checks must run inside a container.

## State after closure

The M3 blocker (13 rounds) is resolved; the shim TP2 serves minicpm5
coherently on the campaign tree with P21/P22/P23 (+ the env-gated M3DBG2/
M3SHD/ARDBG instrumentation, off in production boots). Remaining per plan:
the M3 gate checklist re-run (surface v2, boot gates), then M3P.1/.2
(pluggable engine), then M4 (campaign vs the locked baseline). Tooling
added: m3-hfmlp2/3.py (HF-side component/MoE decomposition runners,
anchor-verified), m3-shdcheck*.py/m3-yscheck.py/m3-ardcheck.py (CPU
crosschecks), m3-probe-fr.sh + m3-hostprobe.py (flake-proof probes),
m3-decode5.py (prompt-id decoder), m3-fl4/fl5/fl7/fl8/fl9/fl10-cycle.sh.

## Round 15 addendum (2026-12-15) 鈥?milestone refinement R2: rebase onto v2026.12.15-shim-v3-m16-dec-ni-adapterplan

User direction: the campaign rebases onto the vendor's M16-DEC state
before M3P. Analyzed PC-side (blobless clones of
Ceng23333/InfiniTensorWorktree + InfiniTorch; note: GitHub resets
HTTP/2 transfers here 鈥?force `http.version=HTTP/1.1` for fetches):

- Target `f50b1e00` = 6 commits past our freeze `54c9ea48`: docs
  (91317e0); bs1 batched generic decode graphs (60e7d46); tree surgery
  (e7046b9: IC/IL content鈫抔itlinks `78a7c159`/`aab60461`, InfiniTorch
  leaf `7bdc4e8`, tags/ dropped); M16-DEC decoupling (2b65923 鈫?IT
  `ea4d1886`, 5 NEW files, zero edits to existing); NI adapter plan
  (f50b1e0 鈫?IT `8ae272b` = `9e906a6`+layout fix: `adapter_plan.py`
  NEW torch-free, `ni.py` `ni_raise(attach=)`, `loader_plan.py`
  `union_rules()` + structured `[loader/<class>]` declines +
  quant-scale detection, `hf/registry.py` plan-attaching declines,
  proofs 11/11).
- IL pin `aab60461` = the same M15 seam commit P9 vendored; IC/IL
  unchanged 鈥?only InfiniTorch advances.
- Pod-only builds (tj-112 source of record, md5-pinned, NOT in git):
  `shim_engine.py` `7be825a0`, `vllm_compat_il.py` `a2de7cfc` (DEC
  build), NEW `vllm_qwen3_moe_model_v3.py` `2a97641a`; vendored_vllm/*
  else unchanged; tests/ gains adapter_plan_probe/proofs +
  run_blocked_probe.sh.
- NOT in the tag: m15b-ff-m4-aringraph (`5ecd3d6`, sibling line 鈥?the
  delivery note itself says never pin from it) 鈫?P23 keeps its role
  and must be RE-PROVEN on the DEC build.
- Plan refined (staged as commit 0025): **M3R** (rebase, 6 steps,
  ~1 day) inserted between M3 and M3P; the M3 formal gate-checklist
  re-run now executes ON the rebased base (m15b series = rollback of
  record); M3P.1 re-scoped from build-the-registry to
  adopt-the-upstream-adapter-plan (register minicpm5_moe, retire P13
  onto surface_classes declaration, decline carries the plan, stub
  dry-run proof); M3P.2 unchanged (still unlanded upstream); risks
  8鈥?1 added (pod-source dependency, P23 re-proof, gate conflation,
  IL/P9 identity); MoE library follow-up records upstream donor #2
  (`moe.py` + qwen3_moe v3, DEC-M2 173.53 鈮?178.73 ms/tok on 30B-A3B).
