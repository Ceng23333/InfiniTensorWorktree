# TRUE submodule state of this tag (corrected 2026-12-08)

The pod worktree (tj-yklw) has NO git — its InfiniCore/InfiniLM were plain
patched checkouts, so the original pin SHAs (IC f9c11542, IL 3970b94 from the
2026-11-25 MANIFEST) did NOT represent the content this shim was built and
gated against. Corrected by publishing the exact working-tree content as
worktree branches and re-pointing this tag's submodule gitlinks:

| Leaf | Exact-content commit | Branch | Notes |
|---|---|---|---|
| InfiniCore | e94f4102a148e26d2fe3ff7ec56115b85d5ad3a1 | worktree/shim-v3-m7-20261208 (Ceng23333/InfiniCore) | matches base f9c11542 on tracked root files; content includes nested submodules/ leaves |
| InfiniLM | 38fe7737913b76055ab3cecc429a28a5f01f853f | worktree/shim-v3-m7-20261208 (Ceng23333/InfiniLM) | patched vendored state (aten adaptor, mars_compat, allocators, static-KV patches the shim campaigns ran against); diverges from any upstream commit by design |

Build artifacts excluded from the branches (build/, .xmake/, .pytest_cache/,
*.so, *.a) — rebuild per InfiniLM's normal flow; the shim gates were run
against the pod's local build of exactly this content.

Base pins for lineage reference: IC base f9c11542 (root files identical),
IL base 3970b94 (2026-11-25 pin; pod tree had advanced ~600 paths beyond it,
closest upstream cd35317c0fcc).
