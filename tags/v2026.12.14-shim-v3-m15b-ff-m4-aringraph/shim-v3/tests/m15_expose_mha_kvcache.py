#!/usr/bin/env python
"""M15 E2 EXPOSURE — wire the mha_kvcache op into the infinicore python
surface (the InfiniLM-team milestone deliverable for unblocking W3/E2).

Discovery (2026-12-12): the C++ op is COMPLETE —
  csrc/infinicore/src/ops/mha_kvcache/        (flash::mha_fwd_kvcache)
  include/infinicore/ops/mha_kvcache.hpp      (op::mha_kvcache / _ functional)
  csrc/infinicore/src/pybind11/ops/mha_kvcache.hpp (bind_mha_kvcache)
but ORPHANED: pybind11/ops.hpp never includes/calls it, so
`_infinicore.mha_kvcache` does not exist and infinicore.ops lacks the
wrapper. This patch:
  1. pybind11/ops.hpp: include + bind_mha_kvcache(m)   (alphabetical slot)
  2. python/infinicore/ops/__init__.py: append the python wrapper
  3. back up python/infinicore/lib/*.so (.bak-m15e2) for instant rollback
REBUILD (separate step): cd $IL && xmake build infinicore_runtime
Idempotent: refuses to double-apply. Additive-only: no existing export or
compute path changes.
"""
import glob
import os
import shutil

IL = os.environ.get(
    "IL",
    "/private/zenghua/worktrees-xstream-20261207/InfiniTensorWorktree"
    "-qwen3-235b/InfiniLM")

# ---- 1) pybind11/ops.hpp --------------------------------------------------
hpp_path = os.path.join(IL, "csrc/infinicore/src/pybind11/ops.hpp")
hpp = open(hpp_path).read()
if "bind_mha_kvcache" in hpp:
    print("[m15e2] ops.hpp already wired")
else:
    assert '#include "ops/matmul.hpp"' in hpp, "unexpected ops.hpp layout"
    assert "    bind_matmul(m);" in hpp, "unexpected ops.hpp layout"
    hpp = hpp.replace(
        '#include "ops/mul.hpp"',
        '#include "ops/mha_kvcache.hpp"\n#include "ops/mul.hpp"', 1)
    hpp = hpp.replace(
        "    bind_matmul(m);",
        "    bind_matmul(m);\n    bind_mha_kvcache(m);", 1)
    open(hpp_path, "w").write(hpp)
    print("[m15e2] ops.hpp wired (include + bind)")

# ---- 2) python wrapper ----------------------------------------------------
py_path = os.path.join(IL, "python/infinicore/ops/__init__.py")
py = open(py_path).read()
if "def mha_kvcache" in py:
    print("[m15e2] python wrapper already present")
else:
    py += '''

def mha_kvcache(q, k_cache, v_cache, seqlens_k, block_table, scale,
                alibi_slopes=None, *, out=None):
    """Flash-attention KV-cache decode over a paged KV cache (M15 E2).

    q [B, Tq, H, D]; k/v caches [NB, BS, KVH, D] (paged layout);
    seqlens_k [B] int32 = total KV length per request;
    block_table [B, max_blocks] int32; scale = 1/sqrt(head_size).
    """
    raw_alibi = None if alibi_slopes is None else _unwrap(alibi_slopes)
    arguments = (
        _unwrap(q),
        _unwrap(k_cache),
        _unwrap(v_cache),
        _unwrap(seqlens_k),
        _unwrap(block_table),
        raw_alibi,
        scale,
    )
    if out is None:
        return Tensor(_infinicore.mha_kvcache(*arguments))
    _infinicore.mha_kvcache_(_unwrap(out), *arguments)
    return out
'''
    open(py_path, "w").write(py)
    print("[m15e2] python wrapper appended to infinicore/ops/__init__.py")

# ---- 3) rollback backups --------------------------------------------------
for so in (glob.glob(os.path.join(IL, "python/infinicore/lib/_infinicore*.so"))
           + [os.path.join(IL, "python/infinicore/lib/libinfinicore_runtime.so")]):
    if os.path.exists(so) and not os.path.exists(so + ".bak-m15e2"):
        shutil.copy2(so, so + ".bak-m15e2")
        print("[m15e2] backed up", os.path.basename(so))
print("[m15e2] PATCH DONE — next: cd $IL && xmake build infinicore_runtime")
