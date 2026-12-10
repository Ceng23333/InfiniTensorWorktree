# LOCK v2026.12.10-shim-v3-m9-cpresume (2026-12-10)

cp-profile-8b-resume campaign promoted tree frozen (Gate A SURPASSED).
Candidate md5: c51915c9615e36cb4c2879ce3da1ed74
  = vendored_vllm/m9_captured_paged.py (iter-4b L-wholelayer-torchonly,
  2 torch CUDA graphs/layer, ic GEMMs -> bitwise torch matmuls).
Result: cp_decode_ms_tok 37.1675 -> 22.1461 (-40.4%), gm82 bitwise PASS.
Baseline pin cp-paged-8b-gateA snapshot 37.1675 tol 5%; ledger + iter docs
under cp-resume/. Rollback base for any further change: this manifest.
Ship decision remains human-owned (Gate B 13.2895 not reached).
