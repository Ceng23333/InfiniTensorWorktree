# minicpm5-16a3 qy shim - full-graph prefill (iter10)

Tag: v2026.12.17-minicpm5-16a3-qy-prefill-graph
Parent: v2026.12.17-minicpm5-16a3-qy-capture-surpass (9e6ccfe)

## Added (iter10, vLLM piecewise-capture policy)
- T-bucket prefill capture on the F-M4 machinery: _capture_at(B) with
  B-sized statics; padded bundle builder (slot pad-repeat, cu_seqlens (0,B),
  total_kv=past+B feed invariant); _pfv2_replay (pad -> bucket replay ->
  last-real-row logits); dispatch for T>1 prefills; eager fallback beyond
  buckets/window.
- _segA dynamic T; 4-D per-row causal mask in _segA_generic; chunked
  gather+bmm MoE (bounds (T*topk,inter,H) materialization, fp32 accum);
  table rope in _segA (vendored rotary int(pos.max()) sync is
  capture-illegal mid-capture) with NameError fallback for pre-generic G1;
  MoE debug gated behind M3DBG2 (iter8 lever, AR desync fix).
- PYTORCH_CUDA_ALLOC_CONF passthrough; PF_BUCKETS/G1/GC_TOLERANT envs.

## Serving result
- prefill bucket-128 captured (28+1 graphs, both ranks); prefill+decode
  requests fully graph-replayed: 48-token request 26.4s (0.55 s/token) vs
  102s eager; fiducial shim_tokps 2.686, success 1.0 (iter-10 ledger ACCEPT,
  autohelix trace ok). TTFT p95 at the P4 bench shape unchanged (queue
  dominated) - single-request TTFT improved 32s -> ~9s.
- detok byte-marker rendering verified PRE-EXISTING on eager (A/B).

## Boot env
INFINITORCH_M15_TP_CAPTURE=1 INFINITORCH_M15_TP_GENERIC=1
INFINITORCH_M15_PF_BUCKETS=128 INFINITORCH_M15_G1_TOLERANT=1
INFINITORCH_M15_GC_TOLERANT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
