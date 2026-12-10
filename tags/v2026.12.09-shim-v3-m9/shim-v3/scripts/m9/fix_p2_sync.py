#!/usr/bin/env python
"""P2 fix — ic-stream sync in the M9 GEMM branch (gm83 race, F-M8-P1-8 class:
torch.cuda.synchronize does not cover ic/hcblas streams; infinicore context
sync_stream does — the qwen3.py precedent at line 673)."""
import sys

P = "/private/zenghua/worktrees-xstream-20261207/shim-v3/vendored_vllm/vllm_compat_v3.py"
src = open(P).read()

OLD = """            # F-M8-P1-8 barrier kept (hcblas stream visibility)
            _torch.cuda.synchronize()
            return res"""
NEW = """            # F-M8-P1-8 barrier: ic stream sync FIRST — torch.cuda.synchronize
            # does not cover ic/hcblas streams (gm83 p0 fork race under P=4
            # interleaving); context.sync_stream is the qwen3.py precedent.
            from infinicore import context as _ictx
            _ictx.sync_stream()
            _torch.cuda.synchronize()
            return res"""

if OLD not in src:
    print("FIX_FAIL: anchor not found")
    sys.exit(1)
open(P, "w").write(src.replace(OLD, NEW, 1))
print("FIX_OK")
