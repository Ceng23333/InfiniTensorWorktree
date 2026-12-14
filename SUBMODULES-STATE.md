# TRUE submodule state of tag v2026.12.14-shim-v3-m15b-clean-freeze-bs1
# (submodule-sha reconstruction, 2026-12-14, gated on bs1 smoke reproduction)

The bs1 freeze tag carried InfiniCore/ and InfiniLM/ as full content trees
(8692066e46f7… / 62db3a868ba5…, 1,832 + 2,338 files). This commit converts
them to submodule gitlinks at pins whose trees are the reconstructed
verified content, and adds InfiniTorch as a third leaf.

## Pins (exact-content commits, root-layout trees)

| Leaf | Pin commit | Branch | Tree | Verification |
|---|---|---|---|---|
| InfiniCore | 78a7c159755c695fe8f2793ffb290e6a4f688605 | worktree/shim-v3-m15b-20261214 (Ceng23333/InfiniCore) | 8692066e46f74308e0bee19b1682a291ce356e05 | EXACT — reconstruction verdict: 1,832/1,832 blobs match, 0 missing, no pod drift; tree sha == recorded freeze tree |
| InfiniLM | aab604616b316ef5af56727bcbc6c58a37b06b9c | adapt/shim-m15b-patches (Ceng23333/InfiniLM) | 01caaa9252e8ce338e79c6a064ac5f34adbd1bf7 | freeze base restored (b9b8468a, tree 62db3a868ba5…, 2,333/2,338 blobs byte-verified) + the 5-file M15 delta applied; diff-tree vs freeze = exactly the 5 patched paths |
| InfiniTorch | 7bdc4e8cade24e0b439730c4b618fcf138f66a31 | main (Ceng23333/InfiniTorch) | initial import from the shim-v3 campaign worktree (tj-112, 2026-12-14 16:09 +08) | new leaf added at this reconstruction |

The InfiniLM pin tree = freeze tree with EXACTLY these 5 entries updated
(the M15 campaign's vendor deltas, sha-verified against
artifacts/gg/infinilm_delta.tgz sha256 76352af83092c1fa…):

| file | freeze blob | pod blob |
|---|---|---|
| csrc/infinicore/src/pybind11/ops.hpp | 02cee337… | 378bc319… (E2 exposure: ops.hpp wired) |
| python/infinicore/ops/__init__.py | ea10da7e… | c30eab84… (E2: ops.mha_kvcache wrapper) |
| python/infinilm/base_config.py | 7819be9d… | 52a52356… (--model-backend: base_config arg) |
| python/infinilm/llm/llm.py | 27cf328b… | 243536e7… (--model-backend: AsyncLLMEngine plumb) |
| python/infinilm/server/inference_server.py | f54bce4d… | 19049592… (--model-backend: server pass) |

Provenance notes:

- Reconstruction per profile/PLAN-reconstruct-vendor-shas-20261214.md
  (phases 0-2 executed 2026-12-14 15:5x +08). Pod extras (2,185 files =
  pytest_cache/xmake/build caches) are excluded from the pins by
  construction — pins carry the expected-path content only.
- The pod-side reconstruction JSON records reconstructed_root
  69fa710b6afb… for InfiniLM: that figure is the freeze tree with the 5
  mismatched paths OMITTED (the pod builder drops unmatched files). The
  pin tree above (freeze with the 5 paths swapped to their pod blobs) is
  the faithful "freeze + documented delta" content and is what this tag
  references. InfiniCore's EXACT verdict cross-validates the two methods
  (identical tree sha from both the pod serializer and native git).
- Layout differs from the m7 pins (which nested content under
  <leaf>/<leaf>/ with build artifacts excluded): these pins are root-layout
  — path-for-path identical to the freeze tag content, so `git diff` of a
  submodule checkout against this tag is clean.
- Gate: before this commit, the bs1 freeze smoke was REPRODUCED on tj-112
  (2026-12-14 16:26-16:4x +08, cards 4-7, B=2): all 4 ranks
  `bs_capture graphs=36`, `bs_gate all_tok_match=true`, row0 maxdiff
  0.171875, row1 maxdiff 12.439453125, exitcode=0 — byte-identical
  recorded fields vs bs_gate_main_20261214.out (evidence:
  shim-v3 artifacts/gg/bsm1_20261214/bs_gate_repro_20261214.out).
